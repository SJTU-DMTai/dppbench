from pathlib import Path

from ...dataset import TabularData


class AdultPaperData(TabularData):
    """Seed-specific OpenML partitions prepared by run_adult_paper.py."""

    def __init__(self, data_dir=None):
        super().__init__(name="AdultPaper")
        self.data_dir = str(data_dir or Path(__file__).parent / "data")
        self.target_col = "income"

    def load_data(self):
        path = Path(self.data_dir).parent / "std_test" / "train_frozen.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run scripts/run_adult_paper.py to prepare the seeded splits.")
        self.train_df = self._read_frozen_training(path)
        return self.train_df, self.test_df
