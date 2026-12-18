.PHONY: download-data build up

download-data:
	# download the external Kaggle datasets into data/raw/datasets
	python scripts/data_preprocessing/download_external_datasets.py

build:
	# build docker image using mamba-based Dockerfile
	docker-compose build

up:
	# start JupyterLab service
	docker-compose up --build
