"""Training variants sharing the same Base initialization and perturbed student stream."""

MAIN_ARM = "aefd"
SD_VIEW = {MAIN_ARM: "nominal", "augfm": "none", "same_view": "same"}
ARMS = tuple(SD_VIEW)
