import kaggle

kaggle.api.authenticate()

kaggle.api.dataset_download_files(
    "thevincida/women-harassment-dataset",
    path="data/raw/",
    unzip=True
)

print("Kaggle dataset downloaded!")
