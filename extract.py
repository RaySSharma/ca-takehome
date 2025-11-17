from pathlib import Path

import pandas as pd
from typing import Optional


class ExtractData:
    def __init__(
        self,
        mstreams_path: str,
        instagram_path: str,
        social_week_path: str,
        output_dir: str,
    ):
        self.mstreams_path = mstreams_path
        self.instagram_path = instagram_path
        self.social_week_path = social_week_path
        self.output_dir = output_dir
        self.data_mstreams: Optional[pd.DataFrame] = None
        self.data_insta: Optional[pd.DataFrame] = None
        self.data_socials: Optional[pd.DataFrame] = None
        self.data: Optional[pd.DataFrame] = None

    def load_mobile_streams(self):
        # Load mobile stream data only from Spotify (platform_id 24290)
        self.data_mstreams = (
            pd.read_csv(self.mstreams_path, parse_dates=["week_start_date"])
            .query("platform_id == 24290")
            .groupby(["artist_id", "week_start_date"])
            .agg({"number_of_streams": "sum"})
            .reset_index()
        )

    def load_instagram(self):
        insta_aggs = {
            "num_followers": "sum",
            "avg_likes": "mean",
            "avg_comments": "mean",
            "avg_views": "mean",
            "male_amount": "mean",
            "ages_13_17": "mean",
            "ages_18_24": "mean",
            "ages_25_34": "mean",
            "ages_35_44": "mean",
            "ages_45_64": "mean",
            "ages_65_": "mean",
            "notable_users_ratio": "mean",
            "audience_credibility": "mean",
            "engagement_rate": "mean",
        }
        self.data_insta = (
            pd.read_csv(self.instagram_path, parse_dates=["last_updated", "created_at"])
            .rename(columns={"last_updated": "week_start_date"})
            .set_index(["artist_id", "week_start_date"])
            .groupby(
                [
                    pd.Grouper(level="artist_id"),
                    pd.Grouper(level="week_start_date", freq="W"),
                ]
            )
            .agg(insta_aggs)
        )

    def load_socials(self):
        self.data_socials = pd.read_csv(
            self.social_week_path, parse_dates=["week_start_date"]
        ).set_index(["artist_id", "week_start_date"])

    def load_inputs(self):
        self.load_mobile_streams()
        self.load_instagram()
        self.load_socials()

    def build(self):
        if (
            self.data_mstreams is None
            or self.data_insta is None
            or self.data_socials is None
        ):
            raise ValueError("DataFrames not loaded. Call load_* methods first.")
        df = (
            self.data_mstreams.join(
                self.data_socials,
                on=["artist_id", "week_start_date"],
                how="left",
                rsuffix="_social",
            )
            .pivot(
                columns="platform_name",
                index=["artist_id", "week_start_date", "number_of_streams"],
                values="max_following",
            )
            .join(
                self.data_insta,
                on=["artist_id", "week_start_date"],
                how="left",
                rsuffix="_insta",
            )
            .reset_index(level=2, drop=False)
        )

        df["number_of_streams_growth"] = df.number_of_streams.groupby(
            level="artist_id"
        ).diff()
        df["weeks_from_latest"] = (
            df.index.get_level_values("week_start_date").max()
            - df.index.get_level_values("week_start_date")
        ).days // 7

        df = df.reset_index()

        del df["number_of_streams"]
        del df['week_start_date']

        self.data = df

    def save_data(self, filename: Optional[str] = None, index: bool = False) -> Path:
        if self.data is None:
            raise ValueError("No data available to save. Call build() first.")

        base_dir = Path(self.output_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

        if filename is None:
            filename = "cleaned_artist_data.csv"

        out_path = base_dir / filename
        self.data.to_csv(out_path, index=index)
        return out_path

    def get_data(self) -> pd.DataFrame:
        if self.data is None:
            raise ValueError("Pipeline not built. Call build() after loading data.")
        return self.data
