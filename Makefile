CONFIG ?= config.yaml

.PHONY: all train evaluate predict eda
all:
	python run_all.py --config $(CONFIG)
eda:
	python -m src.eda --config $(CONFIG)
train:
	python run_all.py --config $(CONFIG) --only-train
evaluate:
	python -m src.evaluate --config $(CONFIG)
predict:
	python -m src.classify --config $(CONFIG) --input data/hidden_test --output hidden_test_predictions.csv
