# make        -> builds report.pdf (needs pdflatex)
report.pdf: report.tex generated/numbers.tex
	pdflatex -interaction=nonstopmode report.tex >/dev/null
	pdflatex -interaction=nonstopmode report.tex >/dev/null
	pdflatex -interaction=nonstopmode report.tex | tail -3
