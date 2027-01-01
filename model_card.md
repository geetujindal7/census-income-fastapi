# Model Card

For additional information see the Model Cards paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model is a scikit-learn RandomForestClassifier with 160 trees, maximum depth 16, minimum leaf size 2, and random seed 42. It predicts whether an individual's reported annual income exceeds $50,000. The implementation is written in Python 3.12 and uses scikit-learn 1.7.2. Eight categorical fields are one-hot encoded with unknown categories ignored; six numeric fields are passed through unchanged. A fitted LabelBinarizer maps the target classes to 0 (`<=50K`) and 1 (`>50K`). The forest, encoder, and label binarizer are persisted separately as compressed Joblib artifacts.

## Intended Use

The intended use is to demonstrate a supervised classification workflow, evaluation across data slices, and reproducible model serving. The API accepts the 14 fields in the original Census dataset and returns one of the two income labels. The model is for coursework and educational experimentation; it is not intended for employment, lending, insurance, benefits eligibility, or other decisions affecting individuals.

## Training Data

The data is the Adult/Census Income dataset distributed with the Udacity project starter at `data/census.csv`, originally derived from 1994 U.S. Census database records. See the [UCI Adult dataset documentation](https://archive.ics.uci.edu/dataset/2/adult). The provided dataset contains 32,561 records and 14 predictor fields plus the salary target. Surrounding whitespace was removed from CSV fields without changing the original column names or dropping records. The question-mark missing-value marker is retained as a categorical level. A stratified, reproducible 80/20 split with random state 42 produced 26,048 training rows and 6,513 holdout rows. Preprocessing was fit on the training split only.

## Evaluation Data

The evaluation set is the 6,513-row held-out partition from the same provided dataset. It contains 1,568 positive (`>50K`) and 4,945 negative (`<=50K`) cases. The trained preprocessing artifacts were reused unchanged. This is a holdout evaluation, not external validation on a new population or time period.

## Metrics

Precision measures the fraction of positive predictions that are correct. Recall measures the fraction of true positives detected. F1 is the harmonic mean of precision and recall; accuracy is the fraction of all predictions that are correct. The positive class is `>50K`. Undefined slice metrics are set to zero and support counts are reported so they are not mistaken for evidence of established poor performance.

| Metric | Holdout result |
|---|---:|
| Precision | 0.7896 |
| Recall | 0.5912 |
| F1 | 0.6761 |
| Accuracy | 0.8637 |

The model correctly predicts positive income in 927 of 1,568 true positive cases. Its moderate recall indicates that it misses a substantial fraction of positive cases despite reasonably high precision.

The complete `slice_output.txt` reports precision, recall, F1, sample support, actual positives, and predicted positives for all observed values of each of the eight categorical features in the holdout set, including all 16 education values. For example, the Bachelors slice has F1 0.7924 (1,096 records), while the HS-grad slice has F1 0.3779 (2,120 records). The female and male slices have recall 0.5347 and 0.6017, respectively. These differences warrant investigation and do not establish fairness.

## Ethical Considerations

The historical dataset includes sensitive demographic attributes, socioeconomic proxies, and a binary sex field. Differences in representation and past social inequities can affect model behavior. The racial, sex, and country categories reflect the source's historical coding and may not reflect current populations or identities. Slice metrics alone cannot demonstrate fairness or justify use in decisions about individuals. No real personal records should be sent to an openly available educational API, and no personally identifying request data should be collected.

## Caveats and Recommendations

The source is historical and the model is not validated for current income levels, other countries, or future populations. Income is reduced to an outdated binary threshold, and missing categorical values and rare slices may limit validity. Treat very small slices and zero-positive slices with particular caution. Investigate errors and group-level disparities, compare other algorithms and features, remove or assess sensitive attributes as appropriate, evaluate on independent modern data, and calibrate predictions before considering any broader use. The deployed demonstration should not support consequential individual decisions. Load only the trusted model artifacts from this repository, since Joblib/pickle artifacts can execute code when loaded.
