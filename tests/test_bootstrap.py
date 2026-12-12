from __future__ import annotations

import zipfile

import pytest

from scripts import bootstrap
from src.reproducibility import file_sha256
from src.train import train_models


def _zip_dataset(synthetic_transactions, tmp_path):
	csv_path = tmp_path / "source.csv"
	synthetic_transactions.to_csv(csv_path, index=False)
	zip_path = tmp_path / "creditcard.csv.zip"
	with zipfile.ZipFile(zip_path, "w") as archive:
		archive.write(csv_path, arcname="creditcard.csv")
	return zip_path, file_sha256(csv_path)


def test_dataset_is_extracted_and_hash_checked(synthetic_transactions, tmp_path) -> None:
	zip_path, digest = _zip_dataset(synthetic_transactions, tmp_path)
	data_dir = tmp_path / "data" / "raw"

	extracted = bootstrap.ensure_dataset(data_dir, zip_path, expected_sha256=digest)

	assert extracted == data_dir / "creditcard.csv"
	assert file_sha256(extracted) == digest
	assert not list(data_dir.glob("*.partial"))


def test_dataset_with_wrong_hash_is_rejected_and_not_kept(synthetic_transactions, tmp_path) -> None:
	zip_path, _ = _zip_dataset(synthetic_transactions, tmp_path)
	data_dir = tmp_path / "data" / "raw"

	with pytest.raises(bootstrap.BootstrapError, match="SHA-256"):
		bootstrap.ensure_dataset(data_dir, zip_path, expected_sha256="0" * 64)

	assert not (data_dir / "creditcard.csv").exists()
	assert not list(data_dir.glob("*.partial"))


def test_missing_dataset_and_zip_gives_actionable_error(tmp_path) -> None:
	with pytest.raises(bootstrap.BootstrapError, match="creditcard.csv.zip"):
		bootstrap.ensure_dataset(tmp_path / "raw", tmp_path / "missing.zip")


def test_existing_model_is_never_retrained(tmp_path) -> None:
	model_path = tmp_path / "models" / "random_forest__class_weight.joblib"
	model_path.parent.mkdir()
	model_path.write_bytes(b"locked model")

	def must_not_train(*args, **kwargs):
		raise AssertionError("training must not run when the model exists")

	trained = bootstrap.ensure_model(
		model_path, tmp_path / "data.csv", tmp_path / "reports", train=must_not_train
	)

	assert trained is False
	assert model_path.read_bytes() == b"locked model"


def test_missing_model_is_trained_on_validation_only_without_touching_reports(
	synthetic_transactions, tmp_path
) -> None:
	data_path = tmp_path / "creditcard.csv"
	synthetic_transactions.to_csv(data_path, index=False)
	model_path = tmp_path / "models" / "random_forest__class_weight.joblib"
	reports_dir = tmp_path / "reports"
	reports_dir.mkdir()
	calls = []

	def spy_train(*args, **kwargs):
		calls.append(kwargs)
		return train_models(*args, **kwargs)

	trained = bootstrap.ensure_model(
		model_path, data_path, reports_dir, scratch_dir=tmp_path / "scratch", train=spy_train
	)

	assert trained is True
	assert model_path.is_file()
	assert calls[0]["final_evaluation"] is False
	assert calls[0]["model_names"] == ("random_forest",)
	assert calls[0]["strategies"] == ("class_weight",)
	# Reports went to the scratch folder, not to the real reports folder.
	assert not any(reports_dir.iterdir())
	assert (tmp_path / "scratch" / "reports" / "experiment_config.json").is_file()
	# Only the model file is copied; metadata.json in models/ is not overwritten.
	assert sorted(path.name for path in model_path.parent.iterdir()) == [model_path.name]


def test_unknown_experiment_name_is_rejected(tmp_path) -> None:
	with pytest.raises(bootstrap.BootstrapError, match="<model>__<strategy>"):
		bootstrap.parse_experiment_name(tmp_path / "my_model.joblib")
