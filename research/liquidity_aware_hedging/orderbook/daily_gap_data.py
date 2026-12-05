"""Portable read-only loader for verified daily observed SPY/BATS matrices.

This module uses only the standard library, pandas and numpy. It never contacts
IBKR, opens an archive database, fills missing prices or fits a model.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json
import re
import pandas as pd

VERSION='daily-discrete-snapshot-matrix-v1'
KIND='daily_discrete_sampled_orderbook_matrices'
DEPTH_COLUMNS=tuple(f'{side}_{kind}_{rank:02d}' for side in ('bid','ask')
                    for kind in ('price','size') for rank in range(1,11))

def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

class DailyMatrixDataset:
    """Read a local export; verify every artifact before returning observations."""
    def __init__(self,folder,*,expected_manifest_sha256=None):
        self.folder=Path(folder).expanduser().resolve()
        manifest_file=self.folder/'manifest.json'
        self.manifest_sha256=sha256(manifest_file)
        if expected_manifest_sha256 is not None and self.manifest_sha256!=expected_manifest_sha256:
            raise ValueError('The selected manifest differs from the expected saved export')
        self.manifest=json.loads(manifest_file.read_text())
        if (self.manifest.get('status')!='complete' or self.manifest.get('version')!=VERSION
                or self.manifest.get('kind')!=KIND):
            raise ValueError('Select a completed daily snapshot matrix export')
        if any(self.manifest.get(k) is not False for k in
                ('invalid_rows_removed','missing_observations_imputed','quality_rules_changed')):
            raise ValueError('Export does not retain the declared unchanged-quality row semantics')
        self.verify_all()
        self.field_dictionary=self._json('field_dictionary.json')
        self.metadata=self._json('metadata.json')
        self.days=tuple(sorted(self.manifest['daily_files']))
        self.coverage=pd.read_csv(self._artifact('coverage.csv'),dtype={'day':'string'},float_precision='round_trip')
        if tuple(sorted(self.coverage.day.astype(str)))!=self.days:
            raise ValueError('Coverage does not include exactly the exported dates')
        if int(self.coverage.snapshot_rows.sum())!=int(self.manifest['snapshot_rows']):
            raise ValueError('Daily coverage total differs from the export manifest')
    def _path(self,relative):
        if not isinstance(relative,str) or ':' in relative or '\\' in relative:
            raise ValueError('Artifact must use a relative package path')
        parts=PurePosixPath(relative)
        if parts.is_absolute() or any(p in ('..','.') for p in parts.parts):
            raise ValueError('Artifact path leaves the package')
        path=self.folder.joinpath(*parts.parts)
        if path.is_symlink() or not path.resolve().is_relative_to(self.folder):
            raise ValueError('Artifact must remain a regular file within the package')
        return path
    def _artifact(self,relative):
        if relative not in self.manifest['artifacts']:
            raise ValueError('Artifact is not covered by the export manifest')
        path=self._path(relative);identity=self.manifest['artifacts'][relative]
        if (not path.is_file() or path.stat().st_size!=identity['bytes']
                or sha256(path)!=identity['sha256']):
            raise ValueError('Saved artifact integrity check failed: '+relative)
        return path
    def _json(self,relative):
        return json.loads(self._artifact(relative).read_text())
    def verify_all(self):
        for relative in self.manifest.get('artifacts',{}):self._artifact(relative)
        return True
    def load_day(self,day):
        """Return all rows, including invalid and off-hours observations."""
        if day not in self.manifest['daily_files']:
            raise KeyError('Choose a day from dataset.days')
        entry=self.manifest['daily_files'][day]
        dtypes={};datetimes=[]
        for name,info in self.field_dictionary.items():
            dtype=info['dtype']
            if dtype.startswith('datetime64'):
                dtypes[name]='string';datetimes.append(name)
            elif dtype in ('bool','boolean'):dtypes[name]='boolean'
            elif re.fullmatch(r'u?int[0-9]+',dtype.lower()):dtypes[name]='Int64'
            elif dtype.startswith('float'):dtypes[name]='float64'
            else:dtypes[name]='string'
        for name in DEPTH_COLUMNS:dtypes[name]='string'
        frame=pd.read_csv(self._artifact(entry['file']),dtype=dtypes,float_precision='round_trip')
        if list(frame.columns)!=list(self.field_dictionary):
            # The dictionary JSON is key-sorted; original CSV column order is
            # intentional. Compare the set, preserve the saved CSV order.
            if set(frame.columns)!=set(self.field_dictionary):
                raise ValueError('Daily columns differ from the field dictionary')
        for name in datetimes:frame[name]=pd.to_datetime(frame[name],format='ISO8601',utc=True,errors='raise')
        if len(frame)!=int(entry['rows']) or not frame.grid_id.is_unique:
            raise ValueError('Daily row identities do not reconcile')
        if len(frame) and not frame.day.astype(str).eq(day).all():
            raise ValueError('A daily file includes rows from another date')
        for flag,key in [('static_usable','static_usable_rows'),('snapshot_rth_eligible','snapshot_rth_eligible_rows')]:
            if frame[flag].isna().any() or int(frame[flag].sum())!=int(entry[key]):
                raise ValueError('Daily eligibility flags differ from the manifest')
        if not frame.loc[~frame.static_usable, list(DEPTH_COLUMNS)].isna().all().all():
            raise ValueError('Invalid observations contain unexpected promoted depth values')
        return frame
    def load_catalog(self):
        """All saved recording metadata; identifiers remain text."""
        return pd.read_csv(self._artifact('sessions.csv.gz'),dtype='string',float_precision='round_trip')
    def load_gaps(self):
        """Explicit local separations; elapsed time is not outage duration."""
        return pd.read_csv(self._artifact('gap_ledger.csv.gz'),dtype='string',float_precision='round_trip')
    def iter_days(self):
        for day in self.days:yield day,self.load_day(day)

def depth_matrix(frame,*,numeric=False):
    """n×40 view aligned to the original daily rows; never fills or drops rows."""
    matrix=frame.loc[:,list(DEPTH_COLUMNS)].copy()
    if numeric:matrix=matrix.apply(pd.to_numeric,errors='coerce')
    matrix.attrs['price_unit']='USD for this SPY/BATS export'
    matrix.attrs['size_unit']='feed-reported units, not independently certified shares'
    matrix.attrs['rows']='all original daily observations in saved order'
    return matrix


def load_gap_daily_source(folder, *, expected_manifest_sha256):
    """Load original and wide views from the actual daily matrices, never raw DB.

    The original-column view is suitable for unchanged strict research helpers.
    The full daily view keeps all snapshot masks, native boundaries and prices.
    Source-only excluded dates remain in the complete recording catalog.
    """
    if (not isinstance(expected_manifest_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_manifest_sha256)):
        raise ValueError("Pin the expected daily export manifest identity")
    dataset = DailyMatrixDataset(folder,
        expected_manifest_sha256=expected_manifest_sha256)
    all_days = [frame for _, frame in dataset.iter_days()]
    if not all_days:
        raise ValueError("The daily export has no catalogued dates")
    daily_frames = pd.concat(all_days, ignore_index=True)
    original_fields = [name for name in daily_frames
        if dataset.field_dictionary[name].get("original_field") is True]
    required = {"grid_id", "session_id", "day", "decision_ns", "decision_us",
                "receipt_time", "valid", "clock_qualified",
                "raw_watermarks_match", "timing_eligible",
                "ask_ladder_json", "bid_ladder_json"}
    if not required.issubset(original_fields):
        raise ValueError("Daily matrices lack original research source fields")
    frames = daily_frames.loc[:, original_fields].copy()
    if (len(frames) != dataset.manifest["snapshot_rows"]
            or not frames.grid_id.is_unique):
        raise ValueError("Daily source rows or original identities do not reconcile")
    sessions = dataset.load_catalog()
    for name in ("clock_qualified", "raw_watermarks_match", "timing_eligible"):
        if name not in sessions or not sessions[name].isin(["True", "False"]).all():
            raise ValueError("Recording qualification flags are not explicit")
        sessions[name] = sessions[name].map({"True": True, "False": False}).astype(bool)
    if (sessions.session_id.duplicated().any()
            or len(sessions) != dataset.metadata["catalog_recordings"]
            or not set(frames.session_id).issubset(set(sessions.session_id))):
        raise ValueError("Original row and recording catalogs differ")
    dataset.verify_all()
    return {"frames": frames, "daily_frames": daily_frames, "sessions": sessions,
            "coverage": dataset.coverage.copy(),
            "field_dictionary": dataset.field_dictionary,
            "metadata": dataset.metadata,
            "source_identity": {"manifest_sha256": dataset.manifest_sha256,
                "artifacts": dataset.manifest["artifacts"],
                "loaded_rows": len(frames), "original_fields": original_fields,
                "recordings": len(sessions), "catalog_dates": list(dataset.days),
                "raw_database_opened": False, "broker_contacted": False}}
