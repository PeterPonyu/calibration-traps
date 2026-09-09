# Paper E2 adapter for manifest-derived four-panel summaries.

# Layout components live beside this file. Resolve the directory
# deterministically: renderer-defined fig_dir, else the directory of the
# file currently being sourced, else getwd()/papers/figs.
.ofile_dir <- tryCatch({
  f <- sys.frame(1)$ofile
  if (is.null(f)) NULL else dirname(normalizePath(f))
}, error = function(e) NULL)
.layout_candidates <- c(
  if (exists("fig_dir")) fig_dir,
  .ofile_dir,
  file.path(getwd(), "papers", "figs"),
  getwd()
)
.layout_dir <- NULL
for (cand in .layout_candidates) {
  if (!is.null(cand) && file.exists(file.path(cand, "paper_theme_safe.R"))) {
    .layout_dir <- cand
    break
  }
}
if (is.null(.layout_dir)) {
  stop("E2_panel_contract.R cannot locate paper_theme_safe.R beside it",
       call. = FALSE)
}
if (!exists("paper_theme_safe")) {
  source(file.path(.layout_dir, 'paper_theme_safe.R'), local = FALSE)
}
if (!exists("load_layout_config")) {
  source(file.path(.layout_dir, 'layout_utils.R'), local = FALSE)
}

load_E2_panel_summary <- function(artifact, root = getwd()) {
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("Paper E2 panel summaries require the jsonlite package", call. = FALSE)
  }
  path <- file.path(root, "papers", "figs", "summaries", paste0(artifact, ".json"))
  if (!file.exists(path)) {
    stop(sprintf("missing Paper E2 panel summary: %s", path), call. = FALSE)
  }
  summary <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  if (!identical(summary$artifact, artifact)) {
    stop(sprintf("Paper E2 summary artifact mismatch: expected %s", artifact),
         call. = FALSE)
  }
  if (!identical(as.integer(summary$panel_count), 4L) ||
      !is.list(summary$panels) || length(summary$panels) != 4L) {
    stop("Paper E2 summary must contain exactly four panels", call. = FALSE)
  }
  ids <- vapply(summary$panels, function(panel) as.character(panel$id), character(1))
  if (!identical(ids, letters[1:4])) {
    stop("Paper E2 summary panel IDs must be a, b, c, d", call. = FALSE)
  }
  for (i in seq_along(summary$panels)) {
    panel <- summary$panels[[i]]
    question <- as.character(panel$question)
    sources <- as.character(unlist(panel$sources, use.names = FALSE))
    if (length(question) != 1L || anyNA(question) || !nzchar(trimws(question)) ||
        !length(sources) || anyNA(sources) || any(!nzchar(trimws(sources)))) {
      stop(sprintf("Paper E2 summary panel %s lacks question/source metadata", ids[[i]]),
           call. = FALSE)
    }
  }
  summary
}

# ── Panel letters: ONE layer, owned here ─────────────────────────────────────
# Every Paper E2 figure carries exactly one (a)–(d) layer: bold 11pt letters on
# plot.tag, anchored at the top-left corner of each panel's inner region
# (x = 0, y = 1 npc, hjust = 0, vjust = 0), i.e. sitting in the panel's top
# margin above title, legend and axis. Titles stay descriptive only.
#
# Why plot.tag and not a "**(a)**" fold into the title: the tikz tier cannot
# carry markdown bold (fig_pipeline's .fp_demarkdown_title flattens it to a
# plain "(a)"), whereas face="bold" on plot.tag is emitted by tikzDevice as
# \bfseries. Under FIG_STRIP_TITLES the descriptive titles are dropped and the
# tags are untouched, so both tiers end up with the same single label layer.
# The top margin (see E2_layout_config.yaml plot_margin) must be >= ~14pt so
# the tag never sits on the top y tick label once the title row is stripped.
E2_TAG_SIZE <- 11
E2_TAG_THEME <- ggplot2::theme(
  plot.tag = ggplot2::element_text(face = "bold", size = E2_TAG_SIZE,
                                   hjust = 0, vjust = 0),
  plot.tag.position = c(0, 1)
)

# Remove any hand-written "(a) " / "**(a)** " prefix from a panel title so the
# plot.tag is the sole letter. Applied with `&` so nested patchworks are reached.
.fp_strip_E2_title_letter <- structure(list(), class = "fp_strip_E2_title_letter")
ggplot_add.fp_strip_E2_title_letter <- function(object, plot, object_name) {
  for (field in c("title", "subtitle")) {
    t <- plot$labels[[field]]
    if (is.character(t) && length(t) == 1L && !is.na(t)) {
      t <- sub("^\\*\\*\\([a-zA-Z]\\)\\*\\*\\s*", "", t)
      t <- sub("^\\([a-zA-Z]\\)\\s*", "", t)
      plot$labels[[field]] <- t
    }
  }
  plot
}

with_E2_panel_tags <- function(p, plot_margin = NULL) {
  meta <- attr(p, "figure_panel_metadata", exact = TRUE)
  p <- p & .fp_strip_E2_title_letter
  extra <- E2_TAG_THEME
  if (!is.null(plot_margin)) {
    extra <- extra + ggplot2::theme(plot.margin = plot_margin)
  }
  p <- p +
    patchwork::plot_annotation(tag_levels = "a", tag_prefix = "(",
                               tag_suffix = ")", theme = E2_TAG_THEME) &
    extra
  if (!is.null(meta)) attr(p, "figure_panel_metadata") <- meta
  p
}

compose_E2_four_panel <- function(panels, artifact, width, height, root = getwd()) {
  summary <- load_E2_panel_summary(artifact, root)
  if (!is.list(panels) || length(panels) != 4L) {
    stop("compose_E2_four_panel requires exactly four plots", call. = FALSE)
  }

  config <- load_layout_config(artifact, root, prefix = 'E2')
  wrap_width <- config$title_wrap_width

  enriched <- lapply(seq_along(panels), function(i) {
    panel <- panels[[i]]

    # Titles are descriptive only: any "(a) " the renderer wrote is stripped
    # (the letter lives on plot.tag, see with_E2_panel_tags) and the rest is
    # left-aligned and wrapped to the panel's physical text budget so it cannot
    # spill into the neighbouring column.
    title <- panel$labels$title
    if (inherits(panel, "ggplot") && is.character(title) && length(title) == 1L) {
      clean <- sub("^\\*\\*\\([a-d]\\)\\*\\*\\s*", "", title)
      clean <- sub("^\\([a-d]\\)\\s*", "", clean)
      # ggtext markdown collapses single \n to a space; <br> is the hard break
      wrapped <- paste(strwrap(clean, width = wrap_width), collapse = '<br>')
      panel <- panel + ggplot2::labs(title = wrapped)
    }

    panel <- panel + paper_theme_safe(
      plot_margin = config$plot_margin,
      panel_spacing = config$panel_spacing
    )

    metadata <- summary$panels[[i]]
    with_panel_metadata(
      panel,
      as.character(metadata$question),
      as.character(unlist(metadata$sources, use.names = FALSE))
    )
  })

  composite <- compose_four_panel(
    enriched,
    artifact,
    width,
    height,
    layout = as.character(summary$layout),
    exception_reason = summary$exception_reason,
    legend_layout = as.character(config$legend_layout %||% "outer"),
    legend_height = as.numeric(config$legend_height %||% 0.16),
    legend_direction = as.character(config$legend_direction %||% "horizontal"),
    add_panel_tags = FALSE
  )

  # Legends. compose_four_panel always asks patchwork to COLLECT guides; the
  # collected block then follows the composite-level legend.position, which
  # defaults to "right" and steals a side column from all four panels while
  # the panel-level positions the renderer chose ('top', 'none', ...) are
  # ignored. Paper E2 panels place their own legends deliberately, so unless a
  # figure asks for a shared legend (legend_position and/or a row-gap layout in
  # E2_layout_config.yaml) every panel keeps its own.
  shared_legend <- !is.null(config$legend_position) ||
    identical(as.character(config$legend_layout %||% "outer"), "row-gap")
  meta <- attr(composite, "figure_panel_metadata", exact = TRUE)
  if (shared_legend) {
    if (!is.null(config$legend_position)) {
      composite <- composite & ggplot2::theme(legend.position = config$legend_position)
    }
  } else {
    composite <- composite + patchwork::plot_layout(guides = "keep")
  }
  attr(composite, "figure_panel_metadata") <- meta

  with_E2_panel_tags(composite)
}
