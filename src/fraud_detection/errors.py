"""Application error boundaries; callers retain original exceptions as causes."""


class FraudDetectionError(Exception):
    """Base class for expected application failures."""


class DataValidationError(FraudDetectionError):
    """Input data failed schema or quality checks."""


class ModelArtifactError(FraudDetectionError):
    """A model artifact failed integrity or compatibility checks."""
