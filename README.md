# Census Income Classification and FastAPI Deployment

An educational machine learning project using the Udacity Census Income starter repository, with a Random Forest classifier, fitted preprocessing, holdout and slice metrics, FastAPI inference, unit tests, and GitHub Actions + Render configuration.

**Repository platform:** GitHub  
**Repository URL:** Add the URL of your final GitHub repository here after creating it (or include it in the submission comments).  
**Live API URL:** Add your actual deployed Render service URL after deployment.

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

## 4. Publish to GitHub and enable CI

The selected workflow is GitHub + Render. Create an empty public GitHub repository under your own account, with no generated README or .gitignore. Do not include credentials in repository files.

The ZIP contains a local Git repository and commits. From the extracted project root, set an appropriate local Git author if needed. Add your real GitHub repository as the origin, and put its URL in this README. For example (replace the placeholder with the actual URL):

```bash
git status
git remote -v
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git add README.md
git commit -m "Document GitHub repository URL"
git push -u origin main
```

The `.github/workflows/ci.yml` runs both pytest and flake8 on push and pull requests against main/master using Python 3.12. On GitHub, verify the Actions run passes and then open repository Settings > Rules > Rulesets (or Branches > Branch protection). Protect `main`, require a pull request before merging and require the check named **pytest and flake8** to pass. Configure the rules to prevent bypass where supported, and make later changes through pull requests.

Capture the green GitHub Actions run as `screenshots/continuous_integration.png` (the rubric alternatively accepts an accessible repository URL for this evidence).

## 5. Deploy to Render only after successful CI

After the initial main-branch GitHub Actions run is green, sign in to Render and connect the GitHub account/repository (not the unauthenticated public repository URL). Create a Web Service or a Blueprint from the repository, targeting the protected `main` branch.

The included `render.yaml` specifies a native Python web service with `autoDeployTrigger: checksPass`. If configuring manually, use:

| Render setting | Value |
|---|---|
| Branch | main |
| Runtime | Python |
| Root directory | repository root (leave blank) |
| Build command | `python -m pip install -r requirements.txt && python -m pip install -e . && python -m pytest -q && python -m flake8 .` |
| Start command | `python -m uvicorn main:app --host 0.0.0.0 --port $PORT` |
| Health check path | / |
| Auto-Deploy | After CI Checks Pass |
| Python version | 3.12 (from the committed .python-version) |

The free instance plan is selected in the Blueprint; verify availability in your account before provisioning, and review any potential charges. Using Render's connected GitHub integration avoids storing a deploy hook or API key. The build also runs the tests and lint checks, providing an additional safety gate. See [Render's deployment instructions](https://render.com/docs/deploys#integrating-with-ci).

Once configured, confirm Render Settings shows **After CI Checks Pass** and capture `screenshots/continuous_deployment.png`. Wait for the deployment to succeed. Visit the actual deployed HTTPS root URL in a browser and capture `screenshots/live_get.png` with the greeting and address bar visible.

## 6. Query the deployed service

Use the HTTPS root URL shown in your Render dashboard (not localhost):

```bash
python live_post.py https://YOUR-ACTUAL-SERVICE.onrender.com
```

The script uses the requests library to send one POST to /model, printing the requested URL, HTTP status code, and prediction. Capture the actual successful terminal output as `screenshots/live_post.png`. Never substitute a local response for a live request.

## 7. Final submission checklist

| Required item | State in the local project |
|---|---|
| Original cleaned data, completed model functions and training script | Included |
| Fitted model, encoder, label binarizer | Included and tested |
| Unit tests and API tests for both classes | 12 tests pass locally |
| Lint and sanity check | Pass locally |
| Slice output and model card | Included |
| Swagger UI documentation example | See `screenshots/example.png` |
| GitHub Actions configuration | Included; remote run not yet performed |
| Protected GitHub main branch and accessible repository URL | Configure in GitHub |
| Render CI-gated automatic deployment | Blueprint included; provision and verify |
| `continuous_integration.png` | Capture GitHub run (or supply accessible repo URL) |
| `continuous_deployment.png` | Capture Render after CI-gated deployment |
| `live_get.png` | Capture deployed root URL in browser |
| `live_post.png` | Capture live POST script output |
| Live POST script | Included; run against deployed URL |

The local evidence is not evidence of GitHub Actions or cloud deployment. The submission is not ready for final review until those cloud steps and screenshots are complete.

The starter's ignore rules for model artifacts and screenshots remain in force. The three Joblib artifacts and documentation screenshot are explicitly staged in the local repository when available. For screenshots you capture yourself:

```bash
git switch -c submission-evidence
git add -f screenshots/continuous_integration.png
git add -f screenshots/continuous_deployment.png
git add -f screenshots/live_get.png
git add -f screenshots/live_post.png
git add README.md
git diff --cached --name-only
git commit -m "Add verified CI and live deployment evidence"
git push -u origin submission-evidence
```

Open a pull request to main, confirm the required checks pass, merge, then verify the latest deployment succeeds. Do not commit any credentials, secret deploy-hook URLs, or confidential screenshots. Supply the actual public repository URL in the README or submission comments and select the GitHub repository in Udacity's submission interface.

## Credits

This project is based on [Udacity's starter repository](https://github.com/udacity/nd0821-c3-starter-code). The Census data comes from the [UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult). The original starter license is included.
