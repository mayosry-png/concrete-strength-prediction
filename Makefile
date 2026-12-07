.PHONY: all data train figures test clean

all: figures

data:
	python scripts/01_prepare_data.py

train: data
	python scripts/02_train.py --strategy random
	python scripts/02_train.py --strategy grouped
	python scripts/03_finalize_model.py

figures: train
	python scripts/04_make_figures.py

test:
	python -m pytest -q

clean:
	rm -f reports/metrics*.json reports/predictions_grouped_test.csv reports/results.md
	rm -f reports/figures/*.png models/*.joblib
