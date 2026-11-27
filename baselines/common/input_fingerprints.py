"""Small tabular input/prediction fingerprints, without retaining feature data."""
import hashlib
import json

import numpy as np
import pandas as pd


def frame_fingerprint(frame):
    if not isinstance(frame, pd.DataFrame):
        array = np.asarray(frame)
        if array.ndim == 0:
            array = array.reshape(1, 1)
        elif array.ndim == 1:
            array = array.reshape(-1, 1)
        elif array.ndim > 2:
            array = array.reshape(array.shape[0], int(np.prod(array.shape[1:])))
        frame = pd.DataFrame(array)
    schema = [(str(col), str(dtype)) for col, dtype in zip(frame.columns, frame.dtypes)]
    digest = hashlib.sha256(json.dumps(schema).encode())
    # Bound the temporary hash buffer; include values in model row order, not pandas index.
    for start in range(0, len(frame), 4096):
        chunk = frame.iloc[start:start+4096]
        try:
            hashed = pd.util.hash_pandas_object(chunk, index=False)
        except TypeError:
            hashed = pd.util.hash_pandas_object(chunk.astype(str), index=False)
        digest.update(hashed.to_numpy(dtype="<u8").tobytes())
    return digest.hexdigest()


def evaluate_with_fingerprints(model, X_train, y_train, X_val, y_val, metrics,
                               train_weight=None, val_weight=None, row_ids=None):
    original_predict = model.predict
    captured = {}

    def predict_and_hash(X):
        prediction = original_predict(X)
        captured["validation_predictions"] = frame_fingerprint(
            np.asarray(prediction).reshape(-1, 1))
        return prediction

    had_predict = "predict" in vars(model)
    previous_predict = vars(model).get("predict")
    model.predict = predict_and_hash
    try:
        result = dict(model.evaluate(X_val, y_val, metrics=metrics))
    finally:
        if had_predict:
            model.predict = previous_predict
        else:
            del model.predict
    fingerprints = dict(
        version=1, scope="tabular_model_fit_arguments_and_validation_predict",
        columns=list(map(str, X_train.columns)) if isinstance(X_train, pd.DataFrame) else None,
        train_features=frame_fingerprint(X_train), validation_features=frame_fingerprint(X_val),
        train_labels=frame_fingerprint(np.asarray(y_train).reshape(-1, 1)),
        validation_labels=frame_fingerprint(np.asarray(y_val).reshape(-1, 1)),
        **captured,
    )
    # LightGBM converts datetimes internally; expose that actual input too.
    if type(model).__name__ == "LightGBMModel":
        from dppbench.models.tabular_input import convert_datetime_features
        features = getattr(model, "datetime_features", [])
        fingerprints["train_features"] = frame_fingerprint(convert_datetime_features(X_train, features)[0])
        fingerprints["validation_features"] = frame_fingerprint(convert_datetime_features(X_val, features)[0])
    if train_weight is not None:
        fingerprints["train_weights"] = frame_fingerprint(np.asarray(train_weight).reshape(-1, 1))
    if val_weight is not None:
        fingerprints["validation_weights"] = frame_fingerprint(np.asarray(val_weight).reshape(-1, 1))
    if row_ids is not None:
        fingerprints["validation_row_ids"] = frame_fingerprint(row_ids)
    identity_keys = ["train_features", "validation_features", "train_labels", "validation_labels",
                     "train_weights", "validation_weights", "validation_row_ids"]
    fingerprints["model_input"] = hashlib.sha256(json.dumps(
        {key: fingerprints.get(key) for key in identity_keys}, sort_keys=True).encode()).hexdigest()
    result["input_fingerprints"] = fingerprints
    return result
