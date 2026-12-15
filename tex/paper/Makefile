# Paper (revtex4-2, built with tectonic).  `make` rebuilds the reference list and main.pdf;
# `make figures` regenerates the nine figures (four main-text, five Methods) from the committed data.
# Extra tectonic flags: `make TEXFLAGS="--synctex --keep-logs"`.
TEXLOCAL := $(HOME)/.cache/texlocal
TECTONIC ?= tectonic $(if $(wildcard $(TEXLOCAL)),-Z search-path=$(TEXLOCAL))
TEXFLAGS ?=

all: main.pdf

refs_main.tex: main.tex bibliography.tex tools/bib.py
	python3 tools/bib.py main.tex refs_main.tex

main.pdf: main.tex refs_main.tex $(wildcard figures/*.pdf)
	$(TECTONIC) $(TEXFLAGS) main.tex

figures:
	cd ../.. && python3 scripts/plot_paper_figures.py all

.PHONY: all figures
