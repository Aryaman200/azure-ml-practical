# Azure ML practical project

Iris classifier trained with scikit-learn, registered and served with Azure Machine Learning,
and automated with GitHub Actions.

| Folder | Contents |
| --- | --- |
| `src/` | training script |
| `aml/` | Azure ML CLI v2 YAML files |
| `data/` | training data and a batch scoring sample |
| `tests/` | model smoke test used by CI |
| `.github/workflows/` | CI, training and deployment workflows |

Endpoints bill while they exist. Delete them after the practical:

    az ml online-endpoint delete -n iris-ep-364 --yes
