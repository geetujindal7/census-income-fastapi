# Census Income Classification and FastAPI Deployment

An educational machine learning project using the Udacity Census Income starter repository, with a Random Forest classifier, fitted preprocessing, holdout and slice metrics, FastAPI inference, unit tests, and GitHub Actions + Render configuration.

**Repository platform:** GitHub  
**Repository URL:** https://github.com/geetujindal7/census-income-fastapi  
**Live API URL:** https://census-income-api-nd06.onrender.com/

The repository root is the project root; it contains `main.py`, `setup.py`, and `requirements.txt`. Development and validation use Python 3.12 (locally 3.12.16); CI and hosted deployment use Python 3.12.

## 1. Install and run locally

From the project root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest -v
python -m flake8 .
python sanitycheck.py
```

At the sanity-check prompt, enter `tests/test_api.py`. All 12 local tests passed, covering the three core ML functions, both API prediction classes, GET response, request validation, OpenAPI examples, preprocessing reuse, persistence, and categorical slices. Local verification output is in `evidence/`.

## 2. Data and model

The original Udacity data is included at `data/census.csv` (32,561 records). Its surrounding whitespace has already been trimmed; the original hyphenated column names remain intact. The label is `salary`. If you need to reproduce the preprocessing of the CSV or retrain, run:

```bash
python -m starter.clean_data
python -m starter.train_model
```

Training uses a stratified 80/20 train/test split with random state 42 and fits the encoder only on training data. The output contains:

| Artifact | Purpose |
|---|---|
| `model/model.joblib` | Trained Random Forest |
| `model/encoder.joblib` | Fitted OneHotEncoder |
| `model/label_binarizer.joblib` | Fitted LabelBinarizer |
| `model/metrics.json` | Actual holdout evaluation |
| `slice_output.txt` | All observed categorical holdout slices |
| `model_card.md` | Completed model card |

The pre-trained artifacts already ship with the project, so inference does not require retraining. Only load repository-trusted Joblib files. The holdout precision, recall, F1, and accuracy are 0.7896, 0.5912, 0.6761, and 0.8637, respectively; see the model card for limitations and ethical considerations.

## 3. Start the API and view examples

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ for the welcome response and http://127.0.0.1:8000/docs for Swagger. Expand POST /model to see the two full JSON examples using the original field names. Click Try it out, then Execute to send a prediction request.

- `GET /`: returns a JSON greeting.
- `POST /model`: accepts a Pydantic request body and returns a JSON string, either `"<=50K"` or `">50K"`.

The test cases exercise the real model from disk; they do not mock prediction outputs.

## 4. GitHub Actions continuous integration

The project is published to [GitHub](https://github.com/geetujindal7/census-income-fastapi) using the GitHub Actions workflow in `.github/workflows/ci.yml`. It runs pytest and flake8 on main/master pushes and pull requests using Python 3.12.

The [successful CI run](https://github.com/geetujindal7/census-income-fastapi/actions/runs/53184970768) tested commit `4b47372` on the main branch, and the screenshot is included as `screenshots/continuous_integration.png`.

GitHub branch protection must be enabled on `main` with the **pytest and flake8** check required before merging. Any final evidence changes should be committed and pushed to the repository, then merged with CI passing.

## 5. Render continuous deployment

The public API is deployed on Render using the included Blueprint `render.yaml`. The deployment screenshot shows the successful deployment of the same tested commit, `4b47372`, triggered by the Blueprint on the `main` branch. The service uses the free instance plan.

The Blueprint sets `autoDeployTrigger: checksPass`, so the GitHub integration gates automatic deployment on successful CI checks. The build command also explicitly runs pytest and flake8.

| Render setting | Value |
|---|---|
| Branch | main |
| Runtime | Python |
| Root directory | repository root |
| Build command | `python -m pip install -r requirements.txt && python -m pip install -e . && python -m pytest -q && python -m flake8 .` |
| Start command | `python -m uvicorn main:app --host 0.0.0.0 --port $PORT` |
| Auto-deploy setting | After CI Checks Pass (`autoDeployTrigger: checksPass` in Blueprint) |
| Python version | 3.12 (from .python-version) |

Public endpoints:

- GET greeting: https://census-income-api-nd06.onrender.com/
- Swagger API docs: https://census-income-api-nd06.onrender.com/docs
- POST inference: https://census-income-api-nd06.onrender.com/model

No deploy hook or cloud credentials are required by this repository. The free instance can sleep during inactivity; allow the first request extra time.

## 6. Live API verification

From the project root, run:

```bash
python live_post.py https://census-income-api-nd06.onrender.com
```

The script sends one HTTP POST using requests to the live /model endpoint and prints the prediction and status. A real execution against the deployed API returned:

```
POST https://census-income-api-nd06.onrender.com/model
HTTP status code: 200
Model inference: >50K
```

The actual terminal screenshot is in `screenshots/live_post.png`, and the recorded live output is in `evidence/live_post_output.txt`.

## 7. Evidence and final submission

| Screenshot | Evidence |
|---|---|
| `screenshots/example.png` | Swagger documentation with the complete request example |
| `screenshots/continuous_integration.png` | Passing GitHub Actions run on main |
| `screenshots/continuous_deployment.png` | Successful Render Blueprint deployment on the same tested commit |
| `screenshots/live_get.png` | Browser response from the actual hosted root domain |
| `screenshots/live_post.png` | Actual script output from the hosted API, including HTTP 200 and inference |

The screenshot files and model artifacts are explicitly staged in the local evidence commit despite the starter ignore rules. To finalize a GitHub submission, push the evidence commit to the repository using a pull request if main is protected. Confirm the required checks pass and the latest deployment succeeds. The public repository URL is listed above. Submit using **Select GitHub repo** in Udacity's submission workflow.

The screenshot of the successful Render deployment shows the deployment result, rather than the private Settings page; the checked-in Blueprint is the source of the After CI Checks Pass configuration.

Be sure to verify that main is protected and all five screenshots are present in the final remote repository. Never expose secrets, deploy-hook URLs, or confidential data in commits or screenshots.

## Credits

This project is based on [Udacity's starter repository](https://github.com/udacity/nd0821-c3-starter-code). The Census data comes from the [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult). The original starter license is included.
