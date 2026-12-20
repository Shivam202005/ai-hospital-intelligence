"""Local additive explanations. Contributions describe model outputs, not causality."""
import numpy as np


def additive(names, values, base, expected, unit):
    values = np.asarray(values, dtype=float)
    if len(names) != len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid explanation")
    reconstructed = float(base + values.sum())
    if not np.isclose(reconstructed, expected, atol=2e-5, rtol=1e-5):
        raise ValueError("Explanation failed reconstruction")
    terms = sorted(zip(names, values), key=lambda pair: -abs(pair[1]))
    return dict(base=float(base), reconstructed=reconstructed, unit=unit,
                terms=[dict(feature=str(k), change=float(v)) for k, v in terms])


def forest_paths(forest, frame):
    """Mean change in node value per splitting feature across all trees."""
    values = np.zeros(frame.shape[1])
    base = 0.
    row = frame.to_numpy(dtype=np.float32)[0]
    for estimator in forest.estimators_:
        tree = estimator.tree_
        node = 0
        score = tree.value[:, 0, 0]
        base += score[0]
        while tree.children_left[node] != -1:
            j = tree.feature[node]
            child = (tree.children_left if row[j] <= tree.threshold[node]
                     else tree.children_right)[node]
            values[j] += score[child] - score[node]
            node = child
    n = len(forest.estimators_)
    return additive(frame.columns, values/n, base/n, forest.predict(frame)[0],
                    "admissions · mean tree path changes")


def cat_terms(engine, payload):
    from catboost import Pool
    X = engine.prepare_los_input(**payload)
    cats = engine.artifact['categorical_features']
    for col in cats:
        X[col] = X[col].astype(str)
    model = engine.artifact['advanced_models'][engine.roles['individual_los']]['model']
    pool = Pool(X, cat_features=cats)
    terms = model.get_feature_importance(pool, type='ShapValues')[0]
    return additive(X.columns, terms[:-1], terms[-1], model.predict(pool)[0],
                    "days · CatBoost SHAP before the one-day floor")


def xgb_terms(pipe, frame):
    import xgboost as xgb
    data = pipe.named_steps['preprocessor'].transform(frame)
    booster = pipe.named_steps['model'].get_booster()
    matrix = xgb.DMatrix(data, feature_names=booster.feature_names)
    terms = booster.predict(matrix, pred_contribs=True)[0]
    names = pipe.named_steps['preprocessor'].get_feature_names_out()
    margin = float(booster.predict(matrix, output_margin=True)[0])
    return additive(names, terms[:-1], terms[-1], margin, "log odds · XGBoost SHAP")
