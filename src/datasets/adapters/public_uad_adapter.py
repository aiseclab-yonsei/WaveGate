"""Public proxy dataset adapter."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.datasets.adapters.base_adapter import BaseAdapter
from src.datasets.label_mapping import (
    apply_public_proxy_attack_family,
    apply_public_proxy_domain,
    load_label_map,
)
from src.datasets.manifest_schema import fill_missing_columns, normalize_labels
from src.utils.config import DotDict
from src.utils.logger import get_logger

logger = get_logger(__name__)


class PublicUADAdapter(BaseAdapter):
    """Adapter for public proxy datasets (Replay-Attack, OULU-NPU, FF++, Celeb-DF)."""

    def __init__(self, cfg: DotDict, dummy: bool = False) -> None:
        super().__init__(cfg)
        self.dummy = dummy
        lm_path = cfg.dataset.label_map_path
        self.label_map = load_label_map(lm_path)

    def load_annotations(self) -> pd.DataFrame:
        """Discover and parse available public datasets."""
        if self.dummy:
            return self._build_dummy_annotations()

        frames: list[pd.DataFrame] = []
        data_root = Path(self.cfg.dataset.get_nested("data_root", "data"))

        for ds_name, builder in [
            ("replay_attack", self._build_replay_attack),
            ("oulu_npu", self._build_oulu_npu),
            ("msu_mfsd", self._build_msu_mfsd),
            ("faceforensics_plus_plus", self._build_faceforensics),
            ("celeb_df", self._build_celeb_df),
            ("casia_surf", self._build_casia_surf),
            ("uniattack_plus", self._build_uniattack_plus),
        ]:
            folder = "uniattackdata_plus_plus" if ds_name == "uniattack_plus" else ds_name
            ds_root = data_root / "raw" / folder
            if not ds_root.exists():
                logger.warning(
                    "Dataset '%s' not found at %s - skipping. "
                    "Add the dataset or use --dummy for smoke tests.",
                    ds_name, ds_root,
                )
                continue
            try:
                df = builder(ds_root)
                frames.append(df)
                logger.info("Loaded %d samples from %s", len(df), ds_name)
            except Exception as exc:
                logger.error("Failed to load %s: %s", ds_name, exc)

        if not frames:
            logger.warning("No public datasets found. Returning empty manifest.")
            return pd.DataFrame(columns=["sample_id", "dataset_name", "original_path",
                                         "label_live_attack", "split"])
        return pd.concat(frames, ignore_index=True)

    def build_manifest(self) -> pd.DataFrame:
        """Build canonical manifest from all available public datasets."""
        df = self.load_annotations()
        if len(df) == 0:
            logger.warning("Empty annotation set - manifest will be empty.")

        df = self.map_labels(df)
        df = fill_missing_columns(df)
        df = normalize_labels(df)
        df = self.apply_sampling(df)

        df["notes"] = df.get("notes", "").fillna("") + \
            " [public_proxy: NOT UniAttackData+ official benchmark]"

        self.validate(df)
        self.manifest = df
        return df

    def map_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply public proxy domain and attack family mappings."""
        df = apply_public_proxy_domain(df, self.label_map)
        df = apply_public_proxy_attack_family(df, self.label_map)
        return df

    def _build_dummy_annotations(self) -> pd.DataFrame:
        """Generate synthetic dummy annotations for smoke testing."""
        n = self.cfg.dataset.get_nested("dataset.dummy_samples", 20)
        rng = np.random.default_rng(42)
        rows = []
        splits = ["train"] * int(n * 0.7) + ["val"] * int(n * 0.15) + ["test"] * int(n * 0.15)
        if len(splits) < n:
            splits += ["train"] * (n - len(splits))

        for i in range(n):
            label = i % 3
            is_attack = int(label > 0)
            ds = ["replay_attack", "faceforensics_plus_plus"][label % 2] if is_attack else "replay_attack"
            sample_id = f"dummy_{i:05d}"
            rows.append({
                "sample_id": sample_id,
                "dataset_name": ds,
                "dataset_profile": "public_proxy",
                "adapter_name": "public_uad",
                "identity_id": f"id_{i // 4:03d}",
                "split_group_id": f"id_{i // 4:03d}",
                "video_id": f"v{i:05d}",
                "frame_idx": 0,
                "original_path": f"data/raw/dummy/{sample_id}.jpg",
                "rgb_path": f"data/processed/rgb/public_proxy/{sample_id}.jpg",
                "fft_path": f"data/processed/fft/public_proxy/{sample_id}.jpg",
                "label_live_attack": is_attack,
                "label_domain": label if is_attack else 0,
                "split": splits[i],
                "is_sampled": True,
            })
        df = pd.DataFrame(rows)
        logger.info("Generated %d dummy samples", len(df))
        return df

    def _build_replay_attack(self, ds_root: Path) -> pd.DataFrame:
        """Parse Replay-Attack dataset structure."""
        from tqdm import tqdm

        n_frames_real = int(self.cfg.dataset.get_nested("replay_attack.n_frames_real", 4))
        n_frames_fake = int(self.cfg.dataset.get_nested("replay_attack.n_frames_fake", 2))

        proto_dir = ds_root / "protocols"
        if not proto_dir.exists():
            logger.warning("Replay-Attack: protocols/ not found at %s - skipping", proto_dir)
            return pd.DataFrame()

        split_map = {"train": "train", "devel": "val", "test": "test"}

        video_split: dict[str, str] = {}
        for ds_split, canon_split in split_map.items():
            for proto_name in [
                f"real-{ds_split}.txt",
                f"attack-grandtest-allsupports-{ds_split}.txt",
            ]:
                proto_path = proto_dir / proto_name
                if not proto_path.exists():
                    logger.warning("Replay-Attack: protocol file missing: %s", proto_path)
                    continue
                for raw in proto_path.read_text(encoding="utf-8").splitlines():
                    line = raw.strip().replace("\\", "/")
                    if not line:
                        continue
                    if not line.endswith(".mov"):
                        line = line + ".mov"
                    video_split[line] = canon_split

        if not video_split:
            logger.warning("Replay-Attack: no videos parsed from protocols/ - empty manifest")
            return pd.DataFrame()

        attack_type_re = re.compile(r"^attack_(print|mobile|highdef)_")
        subtype_family = {"print": "print", "mobile": "replay", "highdef": "replay"}

        rows: list[dict] = []
        frames_dir = ds_root / "_frames"

        for rel_path, canon_split in tqdm(
            sorted(video_split.items()), desc="Replay-Attack",
        ):
            video_path = ds_root / rel_path
            if not video_path.exists():
                logger.warning("Replay-Attack: listed video not found: %s", video_path)
                continue

            name = video_path.name
            is_attack = name.startswith("attack_")
            label_val = 1 if is_attack else 0
            n_frames = n_frames_fake if is_attack else n_frames_real

            client_match = re.search(r"client(\d+)", name)
            if not client_match:
                logger.debug("Replay-Attack: no client id in %s - skipping", name)
                continue
            client_id = client_match.group(1)
            identity = f"replay_client{client_id}"

            attack_subtype = None
            support = None
            if is_attack:
                m = attack_type_re.match(name)
                if not m:
                    logger.debug("Replay-Attack: unknown attack type %s - skipping", name)
                    continue
                attack_subtype = subtype_family[m.group(1)]
                support = video_path.parent.name

            stem = video_path.stem
            unique_key = f"{support}_{stem}" if is_attack else stem
            try:
                frame_paths = self._extract_celeb_frames(
                    video_path, frames_dir / unique_key, n_frames,
                )
            except Exception as exc:
                logger.warning("Replay-Attack frame extraction failed for %s: %s",
                               video_path.name, exc)
                continue

            for frame_idx, frame_path in enumerate(frame_paths):
                rows.append({
                    "sample_id":         str(uuid.uuid4()),
                    "dataset_name":      "replay_attack",
                    "dataset_profile":   "public_proxy",
                    "adapter_name":      "public_uad",
                    "identity_id":       identity,
                    "split_group_id":    identity,
                    "video_id":          unique_key,
                    "frame_idx":         frame_idx,
                    "original_path":     str(frame_path),
                    "rgb_path":          "",
                    "fft_path":          "",
                    "label_live_attack": label_val,
                    "label_domain":      -100,
                    "split":             canon_split,
                    "is_sampled":        True,
                    "parent_video_id":   video_path.name,
                    "attack_subtype":    attack_subtype,
                    "capture_device_id": support,
                })

        df = pd.DataFrame(rows)
        if len(df) > 0:
            n_videos = df["video_id"].nunique()
            n_train = (df["split"] == "train").sum()
            n_val   = (df["split"] == "val").sum()
            n_test  = (df["split"] == "test").sum()
            n_real  = (df["label_live_attack"] == 0).sum()
            n_fake  = (df["label_live_attack"] == 1).sum()
            logger.info(
                "Replay-Attack: %d frames from %d videos | "
                "train=%d val=%d test=%d | real=%d fake=%d",
                len(df), n_videos, n_train, n_val, n_test, n_real, n_fake,
            )
        return df

    def _build_oulu_npu(self, ds_root: Path) -> pd.DataFrame:
        """Parse OULU-NPU according to its 4 official protocols."""
        if not ds_root.exists():
            logger.warning("OULU-NPU root not found: %s", ds_root)
            return pd.DataFrame()

        protocols_dir = ds_root / "Protocols"
        if not protocols_dir.exists():
            logger.warning("OULU-NPU Protocols/ not found in %s", ds_root)
            return pd.DataFrame()

        memberships: dict[str, list[tuple[str, str]]] = {}

        def _ingest(proto_label: str, split_name: str, file: Path) -> None:
            if not file.exists():
                return
            for line in file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or "," not in line:
                    continue
                label_str, vid = [s.strip() for s in line.split(",", 1)]
                memberships.setdefault(vid, []).append((proto_label, split_name))

        for split_name in ("Train", "Dev", "Test"):
            _ingest("P1", split_name, protocols_dir / "Protocol_1" / f"{split_name}.txt")
            _ingest("P2", split_name, protocols_dir / "Protocol_2" / f"{split_name}.txt")
            for cam in range(1, 7):
                _ingest(f"P3-{cam}", split_name,
                        protocols_dir / "Protocol_3" / f"{split_name}_{cam}.txt")
                _ingest(f"P4-{cam}", split_name,
                        protocols_dir / "Protocol_4" / f"{split_name}_{cam}.txt")

        if not memberships:
            logger.warning("OULU-NPU protocol files parsed but no entries found.")
            return pd.DataFrame()

        ds_cfg = (self.cfg.dataset.get("oulu_npu", {}) or {})
        n_frames_real = int(ds_cfg.get("n_frames_real", 4))
        n_frames_fake = int(ds_cfg.get("n_frames_fake", 2))

        video_search_dirs = [ds_root / d for d in ("Train_files", "Dev_files", "Test_files")]
        frames_dir = ds_root / "_frames"

        video_index: dict[str, Path] = {}
        for d in video_search_dirs:
            if not d.exists():
                continue
            for ext in (".avi", ".mov", ".mp4"):
                for p in d.rglob(f"*{ext}"):
                    video_index.setdefault(p.stem, p)
        logger.info("OULU-NPU: indexed %d video files on disk", len(video_index))

        import uuid as _uuid
        rows: list[dict] = []
        missing = 0
        for vid, member_list in memberships.items():
            parts = vid.split("_")
            if len(parts) != 4:
                logger.debug("Skipping unrecognised OULU video_id: %s", vid)
                continue
            phone, session, user_id, pai = parts
            try:
                pai_int = int(pai)
            except ValueError:
                continue
            is_live = (pai_int == 1)
            label = 0 if is_live else 1
            n_frames = n_frames_real if is_live else n_frames_fake

            video_path = video_index.get(vid)
            if video_path is None:
                missing += 1
                continue

            split_set = {s for _, s in member_list}
            if "Test" in split_set:
                split = "test"
            elif "Dev" in split_set:
                split = "val"
            else:
                split = "train"

            protocols_str = "+".join(sorted({p for p, _ in member_list}))

            try:
                frame_paths = self._extract_celeb_frames(
                    video_path, frames_dir / vid, n_frames,
                )
            except Exception as exc:
                logger.warning("OULU-NPU frame extraction failed for %s: %s",
                                video_path.name, exc)
                continue

            for frame_idx, frame_path in enumerate(frame_paths):
                sample_id = str(_uuid.uuid4())
                rgb_path = f"data/processed/rgb/{self.cfg.dataset.dataset_profile}/{sample_id}.jpg"
                fft_path = f"data/processed/fft/{self.cfg.dataset.dataset_profile}/{sample_id}.jpg"
                rows.append({
                    "sample_id":         sample_id,
                    "dataset_name":      "oulu_npu",
                    "dataset_profile":   self.cfg.dataset.dataset_profile,
                    "adapter_name":      "public_uad",
                    "identity_id":       f"oulu_user{user_id}",
                    "split_group_id":    f"oulu_user{user_id}",
                    "video_id":          vid,
                    "frame_idx":         frame_idx,
                    "original_path":     str(frame_path),
                    "rgb_path":          rgb_path,
                    "fft_path":          fft_path,
                    "label_live_attack": label,
                    "label_domain":      0 if is_live else 1,
                    "split":             split,
                    "attack_family":     "live" if is_live else "replay_print",
                    "attack_subtype":    {1: "live", 2: "print1", 3: "print2",
                                          4: "replay1", 5: "replay2"}.get(pai_int, "unknown"),
                    "capture_device_id": f"phone{phone}",
                    "session_id":        f"session{session}",
                    "protocol":          protocols_str,
                })

        if missing:
            logger.warning("OULU-NPU: %d/%d videos in protocol files not found on disk",
                            missing, len(memberships))
        logger.info("OULU-NPU: parsed %d videos -> %d frame rows", len(memberships), len(rows))
        return pd.DataFrame(rows)

    def _build_casia_surf(self, ds_root: Path) -> pd.DataFrame:
        """Parse CASIA-SURF protocol files (p1 image protocol)."""
        from tqdm import tqdm

        proto_dir = ds_root / "protocol"
        if not proto_dir.exists():
            logger.warning("CASIA-SURF: protocol/ not found at %s - skipping", proto_dir)
            return pd.DataFrame()

        split_map = {"train": "train", "dev": "val", "test": "test"}
        rows: list[dict] = []

        for ds_split, canon_split in split_map.items():
            proto_path = proto_dir / f"CASIA_SURF@p1_image_{ds_split}.txt"
            if not proto_path.exists():
                logger.warning("CASIA-SURF: protocol file missing: %s", proto_path)
                continue

            for raw in tqdm(
                proto_path.read_text(encoding="utf-8").splitlines(),
                desc=f"CASIA-SURF {ds_split}",
            ):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                rel_path, label_str = parts[0], parts[-1]
                try:
                    label_val = int(label_str)
                except ValueError:
                    continue

                norm = rel_path.replace("\\", "/")
                if norm.startswith("CASIA_SURF/Data/"):
                    norm = norm[len("CASIA_SURF/Data/"):]
                original_path = ds_root / "data" / norm
                if not original_path.exists():
                    logger.debug("CASIA-SURF: missing file %s - skip", original_path)
                    continue

                segments = norm.split("/")
                if len(segments) < 6:
                    continue
                subject = segments[2]
                scenario = segments[3]
                identity = f"casia_surf_{subject}"

                frame_stem = Path(segments[-1]).stem
                try:
                    frame_idx = int(frame_stem)
                except ValueError:
                    frame_idx = 0

                attack_subtype = None if label_val == 0 else "print"

                rows.append({
                    "sample_id":         str(uuid.uuid4()),
                    "dataset_name":      "casia_surf",
                    "dataset_profile":   "public_proxy",
                    "adapter_name":      "public_uad",
                    "identity_id":       identity,
                    "split_group_id":    identity,
                    "video_id":          f"{subject}_{scenario}",
                    "frame_idx":         frame_idx,
                    "original_path":     str(original_path),
                    "rgb_path":          "",
                    "fft_path":          "",
                    "label_live_attack": label_val,
                    "label_domain":      -100,
                    "split":             canon_split,
                    "is_sampled":        True,
                    "parent_video_id":   f"{subject}/{scenario}",
                    "attack_subtype":    attack_subtype,
                })

        df = pd.DataFrame(rows)
        if len(df) > 0:
            n_train = (df["split"] == "train").sum()
            n_val   = (df["split"] == "val").sum()
            n_test  = (df["split"] == "test").sum()
            n_real  = (df["label_live_attack"] == 0).sum()
            n_fake  = (df["label_live_attack"] == 1).sum()
            logger.info(
                "CASIA-SURF: %d frames | train=%d val=%d test=%d | real=%d fake=%d",
                len(df), n_train, n_val, n_test, n_real, n_fake,
            )
        return df

    def _build_uniattack_plus(self, ds_root: Path) -> pd.DataFrame:
        """Parse UniAttackData++ preview release (p1 image protocol)."""
        from tqdm import tqdm

        proto_dir = ds_root / "protocol_preview"
        if not proto_dir.exists():
            logger.warning(
                "UniAttackData++: protocol_preview/ not found at %s - skipping", proto_dir,
            )
            return pd.DataFrame()

        split_map = {"train": "train", "dev": "val", "test": "test"}

        def _classify(segments: list[str], label_val: int) -> tuple[str | None, int]:
            """Return (attack_subtype, domain_int) from the path segments."""
            if label_val == 0:
                return None, 0
            if not segments:
                return "unknown", -100
            top = segments[0]
            if top == "Physical":
                if len(segments) >= 2 and segments[1] == "3D":
                    return "mask", 1
                return "print", 1
            if top == "Digital":
                if len(segments) >= 3 and segments[1] == "adv":
                    if segments[2] == "Pixel_level":
                        return "pixel_adv", 2
                    if segments[2] == "Semantic_level":
                        return "semantic_adv", 2
                if len(segments) >= 2 and segments[1] == "generation":
                    return "generation", 2
                if len(segments) >= 2 and segments[1] == "manipulation":
                    return "manipulation", 2
                return "unknown", 2
            return "unknown", -100

        rows: list[dict] = []

        for ds_split, canon_split in split_map.items():
            proto_path = proto_dir / f"UniAttackData++@p1_image_{ds_split}.txt"
            if not proto_path.exists():
                logger.warning("UniAttackData++: protocol file missing: %s", proto_path)
                continue

            for raw in tqdm(
                proto_path.read_text(encoding="utf-8").splitlines(),
                desc=f"UniAttack {ds_split}",
            ):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 2:
                    continue
                rel_path, label_str = parts[0], parts[-1]
                try:
                    label_val = int(label_str)
                except ValueError:
                    continue

                norm = rel_path.replace("\\", "/")
                prefix = "UniAttackData++/Data_preview/"
                if norm.startswith(prefix):
                    rel_after_root = norm[len(prefix):]
                else:
                    rel_after_root = norm
                original_path = ds_root / "data_preview" / rel_after_root
                if not original_path.exists():
                    logger.debug("UniAttack: missing file %s - skip", original_path)
                    continue

                segments = rel_after_root.split("/")
                attack_subtype, domain = _classify(segments, label_val)

                identity = None
                for i, seg in enumerate(segments):
                    if seg == "frame" and i > 0:
                        identity = segments[i - 1]
                        break
                if identity is None:
                    identity = segments[-2] if len(segments) >= 2 else "unknown"
                identity_id = f"uniattack_{identity}"

                frame_stem = Path(segments[-1]).stem
                try:
                    frame_idx = int(frame_stem)
                except ValueError:
                    frame_idx = 0

                rows.append({
                    "sample_id":         str(uuid.uuid4()),
                    "dataset_name":      "uniattack_plus",
                    "dataset_profile":   "public_proxy",
                    "adapter_name":      "public_uad",
                    "identity_id":       identity_id,
                    "split_group_id":    identity_id,
                    "video_id":          identity,
                    "frame_idx":         frame_idx,
                    "original_path":     str(original_path),
                    "rgb_path":          "",
                    "fft_path":          "",
                    "label_live_attack": label_val,
                    "label_domain":      domain,
                    "split":             canon_split,
                    "is_sampled":        True,
                    "parent_video_id":   "/".join(segments[:-1]),
                    "attack_subtype":    attack_subtype,
                })

        df = pd.DataFrame(rows)
        if len(df) > 0:
            n_train = (df["split"] == "train").sum()
            n_val   = (df["split"] == "val").sum()
            n_test  = (df["split"] == "test").sum()
            n_real  = (df["label_live_attack"] == 0).sum()
            n_fake  = (df["label_live_attack"] == 1).sum()
            n_phys  = (df["label_domain"] == 1).sum()
            n_dig   = (df["label_domain"] == 2).sum()
            logger.info(
                "UniAttackData++: %d frames | train=%d val=%d test=%d | "
                "real=%d fake=%d | physical=%d digital=%d",
                len(df), n_train, n_val, n_test, n_real, n_fake, n_phys, n_dig,
            )
        return df

    def _build_msu_mfsd(self, ds_root: Path) -> pd.DataFrame:
        """Parse MSU-MFSD dataset structure."""
        from tqdm import tqdm

        n_frames_real = int(self.cfg.dataset.get_nested("msu_mfsd.n_frames_real", 4))
        n_frames_fake = int(self.cfg.dataset.get_nested("msu_mfsd.n_frames_fake", 2))
        val_pct       = int(self.cfg.dataset.get_nested("msu_mfsd.val_pct", 15))
        seed          = int(self.cfg.dataset.get_nested("split_seed", 42))

        def _read_list(path: Path) -> set[str]:
            if not path.exists():
                return set()
            ids: set[str] = set()
            for raw in path.read_text(encoding="utf-8").splitlines():
                token = raw.strip()
                if token:
                    ids.add(f"{int(token):03d}" if token.isdigit() else token)
            return ids

        train_subs = _read_list(ds_root / "train_sub_list.txt")
        test_subs  = _read_list(ds_root / "test_sub_list.txt")
        if not train_subs and not test_subs:
            logger.warning(
                "MSU-MFSD: train_sub_list.txt and test_sub_list.txt both missing "
                "at %s - split assignment will fall back to identity-hash only.",
                ds_root,
            )

        attack_subtype_map = {
            "printed_photo": "print",
            "iphone_video":  "replay",
            "ipad_video":    "replay",
        }

        scene_dir = ds_root / "scene01"
        if not scene_dir.exists():
            logger.warning("MSU-MFSD: scene01/ not found at %s - skipping", ds_root)
            return pd.DataFrame()

        rows: list[dict] = []
        frames_dir = ds_root / "_frames"

        for label_name, label_val, n_frames in [
            ("real",   0, n_frames_real),
            ("attack", 1, n_frames_fake),
        ]:
            subdir = scene_dir / label_name
            if not subdir.exists():
                logger.warning("MSU-MFSD: %s dir not found - skipping", subdir)
                continue

            videos = sorted(list(subdir.glob("*.mp4")) + list(subdir.glob("*.mov")))
            logger.info("MSU-MFSD/scene01/%s: %d videos, sampling %d frames each",
                        label_name, len(videos), n_frames)

            for video_path in tqdm(videos, desc=f"MSU-MFSD {label_name}"):
                stem = video_path.stem
                parts = stem.split("_")
                if parts[0] != label_name or parts[-1] != "scene01":
                    logger.debug("MSU-MFSD: unexpected filename, skipping: %s", stem)
                    continue
                if len(parts) < 5 or not parts[1].startswith("client") or len(parts[1]) < 8:
                    logger.debug("MSU-MFSD: bad client token, skipping: %s", stem)
                    continue

                client_id = parts[1][6:]
                device    = parts[2]
                quality   = parts[3]

                if label_name == "real":
                    if len(parts) != 5:
                        logger.debug("MSU-MFSD: real video has unexpected token count: %s", stem)
                        continue
                    attack_subtype = None
                else:
                    if len(parts) < 6:
                        logger.debug("MSU-MFSD: attack video missing attack_type: %s", stem)
                        continue
                    attack_type = "_".join(parts[4:-1])
                    attack_subtype = attack_subtype_map.get(attack_type, attack_type)

                identity = f"msu_client{client_id}"

                if client_id in test_subs:
                    split = "test"
                else:
                    h = int(hashlib.md5(
                        f"{identity}_{seed}".encode("utf-8"),
                    ).hexdigest(), 16) % 100
                    split = "val" if h < val_pct else "train"

                try:
                    frame_paths = self._extract_celeb_frames(
                        video_path, frames_dir / stem, n_frames,
                    )
                except Exception as exc:
                    logger.warning("MSU-MFSD frame extraction failed for %s: %s",
                                   video_path.name, exc)
                    continue

                for frame_idx, frame_path in enumerate(frame_paths):
                    rows.append({
                        "sample_id":         str(uuid.uuid4()),
                        "dataset_name":      "msu_mfsd",
                        "dataset_profile":   "public_proxy",
                        "adapter_name":      "public_uad",
                        "identity_id":       identity,
                        "split_group_id":    identity,
                        "video_id":          stem,
                        "frame_idx":         frame_idx,
                        "original_path":     str(frame_path),
                        "rgb_path":          "",
                        "fft_path":          "",
                        "label_live_attack": label_val,
                        "label_domain":      -100,
                        "split":             split,
                        "is_sampled":        True,
                        "parent_video_id":   video_path.name,
                        "capture_device_id": device,
                        "compression_level": quality,
                        "attack_subtype":    attack_subtype,
                    })

        df = pd.DataFrame(rows)
        if len(df) > 0:
            n_videos = df["video_id"].nunique()
            n_train = (df["split"] == "train").sum()
            n_val   = (df["split"] == "val").sum()
            n_test  = (df["split"] == "test").sum()
            n_real  = (df["label_live_attack"] == 0).sum()
            n_fake  = (df["label_live_attack"] == 1).sum()
            logger.info(
                "MSU-MFSD: %d frames from %d videos | train=%d val=%d test=%d | real=%d fake=%d",
                len(df), n_videos, n_train, n_val, n_test, n_real, n_fake,
            )
        return df

    def _build_faceforensics(self, ds_root: Path) -> pd.DataFrame:
        """Parse FaceForensics++ (c23 videos) directory structure."""
        from tqdm import tqdm

        n_frames_real = int(self.cfg.dataset.get_nested("ffpp.n_frames_real", 8))
        n_frames_fake = int(self.cfg.dataset.get_nested("ffpp.n_frames_fake", 4))
        val_pct       = int(self.cfg.dataset.get_nested("ffpp.val_pct", 15))
        seed          = int(self.cfg.dataset.get_nested("split_seed", 42))

        splits_dir = ds_root / "splits"
        real_split_map: dict[str, str] = {}
        manip_split_map: dict[tuple[str, str], str] = {}
        for split_name in ["train", "val", "test"]:
            split_path = splits_dir / f"{split_name}.json"
            if not split_path.exists():
                continue
            try:
                pairs = json.loads(split_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("FF++ %s.json parse failed: %s", split_name, exc)
                continue
            for pair in pairs:
                if not (isinstance(pair, list) and len(pair) == 2):
                    continue
                a, b = str(pair[0]), str(pair[1])
                real_split_map[a] = split_name
                real_split_map[b] = split_name
                manip_split_map[(a, b)] = split_name
                manip_split_map[(b, a)] = split_name

        if real_split_map:
            logger.info("FF++: official splits loaded (%d real ids, %d manip pairs)",
                        len(real_split_map), len(manip_split_map))
        else:
            logger.warning(
                "FF++: no splits/*.json found at %s - using identity-hash fallback. "
                "Download from "
                "https://github.com/ondyari/FaceForensics/tree/master/dataset/splits "
                "for official benchmark comparability.", splits_dir,
            )

        manip_meta = {
            "Deepfakes":      ("deepfake",         "autoencoder"),
            "Face2Face":      ("face_reenactment", "f2f"),
            "FaceSwap":       ("face_swap",        "graphics"),
            "NeuralTextures": ("face_reenactment", "neural_textures"),
        }

        rows: list[dict] = []
        frames_dir = ds_root / "_frames"

        real_dir = ds_root / "original_sequences" / "youtube" / "c23" / "videos"
        if real_dir.exists():
            videos = sorted(real_dir.glob("*.mp4"))
            logger.info("FF++ original: %d videos, sampling %d frames each",
                        len(videos), n_frames_real)
            for video_path in tqdm(videos, desc="FF++ original"):
                video_id = video_path.stem
                identity = f"ffpp_{video_id}"

                if real_split_map:
                    split = real_split_map.get(video_id)
                    if split is None:
                        continue
                else:
                    h = int(hashlib.md5(
                        f"{identity}_{seed}".encode("utf-8"),
                    ).hexdigest(), 16) % 100
                    split = "val" if h < val_pct else "train"

                try:
                    frame_paths = self._extract_celeb_frames(
                        video_path, frames_dir / f"original_{video_id}", n_frames_real,
                    )
                except Exception as exc:
                    logger.warning("FF++ frame extraction failed for original/%s: %s",
                                   video_path.name, exc)
                    continue

                for frame_idx, frame_path in enumerate(frame_paths):
                    rows.append({
                        "sample_id":         str(uuid.uuid4()),
                        "dataset_name":      "faceforensics_plus_plus",
                        "dataset_profile":   "public_proxy",
                        "adapter_name":      "public_uad",
                        "identity_id":       identity,
                        "split_group_id":    identity,
                        "video_id":          video_id,
                        "frame_idx":         frame_idx,
                        "original_path":     str(frame_path),
                        "rgb_path":          "",
                        "fft_path":          "",
                        "label_live_attack": 0,
                        "label_domain":      -100,
                        "split":             split,
                        "is_sampled":        True,
                        "source_identity_id": identity,
                        "target_identity_id": identity,
                        "parent_video_id":   video_path.name,
                        "compression_level": "c23",
                    })
        else:
            logger.warning("FF++ original dir not found: %s - skipping real videos", real_dir)

        for manip_name, (family, subtype) in manip_meta.items():
            manip_dir = ds_root / "manipulated_sequences" / manip_name / "c23" / "videos"
            if not manip_dir.exists():
                logger.warning("FF++ %s dir not found: %s - skipping",
                               manip_name, manip_dir)
                continue

            videos = sorted(manip_dir.glob("*.mp4"))
            logger.info("FF++ %s: %d videos, sampling %d frames each",
                        manip_name, len(videos), n_frames_fake)

            for video_path in tqdm(videos, desc=f"FF++ {manip_name}"):
                stem = video_path.stem
                parts = stem.split("_")
                if len(parts) != 2:
                    logger.debug("FF++ %s/%s: unexpected filename - skipping",
                                 manip_name, video_path.name)
                    continue
                src_id, tgt_id = parts
                src_identity = f"ffpp_{src_id}"
                tgt_identity = f"ffpp_{tgt_id}"
                primary = tgt_identity

                if manip_split_map:
                    split = manip_split_map.get((src_id, tgt_id))
                    if split is None:
                        continue
                else:
                    h = int(hashlib.md5(
                        f"{primary}_{seed}".encode("utf-8"),
                    ).hexdigest(), 16) % 100
                    split = "val" if h < val_pct else "train"

                try:
                    frame_paths = self._extract_celeb_frames(
                        video_path, frames_dir / f"{manip_name}_{stem}", n_frames_fake,
                    )
                except Exception as exc:
                    logger.warning("FF++ frame extraction failed for %s/%s: %s",
                                   manip_name, video_path.name, exc)
                    continue

                for frame_idx, frame_path in enumerate(frame_paths):
                    rows.append({
                        "sample_id":         str(uuid.uuid4()),
                        "dataset_name":      "faceforensics_plus_plus",
                        "dataset_profile":   "public_proxy",
                        "adapter_name":      "public_uad",
                        "identity_id":       primary,
                        "split_group_id":    primary,
                        "video_id":          stem,
                        "frame_idx":         frame_idx,
                        "original_path":     str(frame_path),
                        "rgb_path":          "",
                        "fft_path":          "",
                        "label_live_attack": 1,
                        "label_domain":      -100,
                        "split":             split,
                        "is_sampled":        True,
                        "source_identity_id": src_identity,
                        "target_identity_id": tgt_identity,
                        "parent_video_id":   video_path.name,
                        "compression_level": "c23",
                        "attack_subtype":    subtype,
                    })

        df = pd.DataFrame(rows)
        if len(df) > 0:
            n_videos = df["video_id"].nunique()
            n_train = (df["split"] == "train").sum()
            n_val   = (df["split"] == "val").sum()
            n_test  = (df["split"] == "test").sum()
            n_real  = (df["label_live_attack"] == 0).sum()
            n_fake  = (df["label_live_attack"] == 1).sum()
            logger.info(
                "FF++: %d frames from %d videos | train=%d val=%d test=%d | real=%d fake=%d",
                len(df), n_videos, n_train, n_val, n_test, n_real, n_fake,
            )
        return df

    def _build_celeb_df(self, ds_root: Path) -> pd.DataFrame:
        """Parse Celeb-DF v2 dataset structure."""
        from tqdm import tqdm

        n_frames_real = int(self.cfg.dataset.get_nested("celeb_df.n_frames_real", 8))
        n_frames_fake = int(self.cfg.dataset.get_nested("celeb_df.n_frames_fake", 4))
        val_pct       = int(self.cfg.dataset.get_nested("celeb_df.val_pct", 15))
        seed          = int(self.cfg.dataset.get_nested("split_seed", 42))

        test_videos: set[str] = set()
        test_list_path = ds_root / "List_of_testing_videos.txt"
        if test_list_path.exists():
            for raw_line in test_list_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    test_videos.add(parts[1].replace("\\", "/").strip())
            logger.info("Celeb-DF: %d videos marked as test from official list",
                        len(test_videos))
        else:
            logger.warning(
                "Celeb-DF: List_of_testing_videos.txt not found at %s - "
                "test split will be identity-hash based only.", test_list_path,
            )

        frames_dir = ds_root / "_frames"
        real_pattern = re.compile(r"id(\d+)_")
        synth_pattern = re.compile(r"id(\d+)_id(\d+)_")

        subsets = [
            ("Celeb-real",      0, n_frames_real, "celeb_real"),
            ("YouTube-real",    0, n_frames_real, "youtube_real"),
            ("Celeb-synthesis", 1, n_frames_fake, "celeb_synth"),
        ]

        rows: list[dict] = []
        for subdir_name, label, n_frames, _tag in subsets:
            subdir = ds_root / subdir_name
            if not subdir.exists():
                logger.warning("Celeb-DF subdir not found: %s - skipping", subdir)
                continue

            videos = sorted(subdir.glob("*.mp4"))
            logger.info("Celeb-DF/%s: %d videos, sampling %d frames each",
                        subdir_name, len(videos), n_frames)

            for video_path in tqdm(videos, desc=f"Celeb-DF {subdir_name}"):
                if subdir_name == "Celeb-real":
                    m = real_pattern.match(video_path.name)
                    src_id = tgt_id = (
                        f"celeb_id{m.group(1)}" if m else f"celeb_unknown_{video_path.stem}"
                    )
                elif subdir_name == "YouTube-real":
                    src_id = tgt_id = f"youtube_{video_path.stem}"
                else:
                    m = synth_pattern.match(video_path.name)
                    if m:
                        src_id = f"celeb_id{m.group(1)}"
                        tgt_id = f"celeb_id{m.group(2)}"
                    else:
                        src_id = tgt_id = f"celeb_synth_{video_path.stem}"

                primary_identity = tgt_id

                video_rel = f"{subdir_name}/{video_path.name}".replace("\\", "/")
                if video_rel in test_videos:
                    split = "test"
                else:
                    h = int(hashlib.md5(
                        f"{primary_identity}_{seed}".encode("utf-8")
                    ).hexdigest(), 16) % 100
                    split = "val" if h < val_pct else "train"

                try:
                    frame_paths = self._extract_celeb_frames(
                        video_path, frames_dir / video_path.stem, n_frames,
                    )
                except Exception as exc:
                    logger.warning("Celeb-DF frame extraction failed for %s: %s",
                                   video_path.name, exc)
                    continue

                for frame_idx, frame_path in enumerate(frame_paths):
                    rows.append({
                        "sample_id":        str(uuid.uuid4()),
                        "dataset_name":     "celeb_df",
                        "dataset_profile":  "public_proxy",
                        "adapter_name":     "public_uad",
                        "identity_id":      primary_identity,
                        "split_group_id":   primary_identity,
                        "video_id":         video_path.stem,
                        "frame_idx":        frame_idx,
                        "original_path":    str(frame_path),
                        "rgb_path":         "",
                        "fft_path":         "",
                        "label_live_attack": label,
                        "label_domain":     -100,
                        "split":            split,
                        "is_sampled":       True,
                        "source_identity_id": src_id,
                        "target_identity_id": tgt_id,
                        "parent_video_id":  video_path.name,
                    })

        df = pd.DataFrame(rows)

        if len(df) > 0:
            n_videos = df["video_id"].nunique()
            n_train = (df["split"] == "train").sum()
            n_val   = (df["split"] == "val").sum()
            n_test  = (df["split"] == "test").sum()
            n_real  = (df["label_live_attack"] == 0).sum()
            n_fake  = (df["label_live_attack"] == 1).sum()
            logger.info(
                "Celeb-DF: %d frames from %d videos | train=%d val=%d test=%d | real=%d fake=%d",
                len(df), n_videos, n_train, n_val, n_test, n_real, n_fake,
            )
        return df

    def _extract_celeb_frames(
        self,
        video_path: Path,
        out_dir: Path,
        n_frames: int,
    ) -> list[Path]:
        """Sample n_frames evenly-spaced frames from a video."""
        import cv2

        expected = [out_dir / f"frame_{i:03d}.jpg" for i in range(n_frames)]
        if all(p.exists() for p in expected):
            return expected

        out_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0

        if total <= 0:
            cap.release()
            return self._extract_frames_ffmpeg(video_path, expected, n_frames)

        try:
            indices = np.linspace(0, max(0, total - 1), n_frames, dtype=int)

            written: list[Path] = []
            for i, target_idx in enumerate(indices):
                out_path = expected[i]
                if out_path.exists():
                    written.append(out_path)
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(target_idx))
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue
                cv2.imwrite(str(out_path), frame)
                written.append(out_path)
            if not written:
                return self._extract_frames_ffmpeg(video_path, expected, n_frames)
            return written
        finally:
            cap.release()

    def _extract_frames_ffmpeg(
        self,
        video_path: Path,
        expected: list[Path],
        n_frames: int,
    ) -> list[Path]:
        """Fallback frame extractor using imageio-ffmpeg's static binary."""
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError(
                f"OpenCV could not decode {video_path} and imageio-ffmpeg "
                f"is not installed. Install with: pip install imageio-ffmpeg"
            ) from exc

        import cv2

        try:
            gen = imageio_ffmpeg.read_frames(str(video_path))
            meta = next(gen)
            width, height = meta["size"]
        except Exception as exc:
            raise RuntimeError(f"ffmpeg open failed for {video_path}: {exc}") from exc

        all_frames: list[bytes] = list(gen)
        total = len(all_frames)
        if total <= 0:
            raise RuntimeError(f"ffmpeg yielded 0 frames for {video_path}")

        indices = np.linspace(0, max(0, total - 1), n_frames, dtype=int)
        written: list[Path] = []
        for i, target_idx in enumerate(indices):
            out_path = expected[i]
            if out_path.exists() and out_path.stat().st_size > 0:
                written.append(out_path)
                continue
            raw = all_frames[int(target_idx)]
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
            cv2.imwrite(str(out_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if out_path.exists() and out_path.stat().st_size > 0:
                written.append(out_path)
        return written
