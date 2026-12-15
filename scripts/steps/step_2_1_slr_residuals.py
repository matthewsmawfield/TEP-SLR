#!/usr/bin/env python3

import argparse
import json
import math
import os
import re
import sys
import time
import gzip
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Force unbuffered output for real-time logging
os.environ["PYTHONUNBUFFERED"] = "1"

# Setup path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logger import TEPLogger, set_step_logger
from utils.plot_style import apply_paper_style

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "slr"
LOGS_DIR = PROJECT_ROOT / "logs"
OUTPUTS_DIR = PROJECT_ROOT / "results" / "outputs"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

for d in [DATA_ROOT, LOGS_DIR, OUTPUTS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

logger = TEPLogger("step_2_1", log_file_path=LOGS_DIR / "step_2_1_slr_residuals.log")
set_step_logger(logger)

C_M_S = 299_792_458.0


def normalize_satellite_name(s: str) -> str:
    raw = str(s or "").strip().lower()
    if not raw:
        return "unknown"

    # Common CRD naming variants: remove separators.
    key = re.sub(r"[^a-z0-9]+", "", raw)

    # Canonicalize known targets (official ILRS/IAG SP3-c IDs: L51/L52=LAGEOS-1/2, L53/L54=Etalon-1/2, L60/L67=LARES/LARES-2).
    aliases = {
        "l51": "lageos1",
        "lageos1": "lageos1",
        "lageosi": "lageos1",
        "lageos01": "lageos1",
        "l52": "lageos2",
        "lageos2": "lageos2",
        "lageosii": "lageos2",
        "lageos02": "lageos2",
        "l53": "etalon1",
        "et1": "etalon1",
        "etalon1": "etalon1",
        "etalon01": "etalon1",
        "l54": "etalon2",
        "et2": "etalon2",
        "etalon2": "etalon2",
        "etalon02": "etalon2",
        "l60": "lares",
        "lares": "lares",
        "lares1": "lares",
        "l67": "lares2",
        "lares2": "lares2",
    }

    return aliases.get(key, raw)


def get_auth() -> Optional[Tuple[str, str]]:
    import netrc

    try:
        auth = netrc.netrc().authenticators("urs.earthdata.nasa.gov")
        if auth:
            return (auth[0], auth[2])
    except Exception:
        pass

    user = os.getenv("CDDIS_USER")
    passwd = os.getenv("CDDIS_PASS")
    if user and passwd:
        return (user, passwd)

    return None


def parse_yyyy_mm_dd(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def _extract_filename_from_list_line(line: str) -> Optional[str]:
    s = line.strip()
    if not s:
        return None
    if s.lower().startswith("total"):
        return None

    parts = s.split()
    if not parts:
        return None

    if parts[0].startswith("-") or parts[0].startswith("d"):
        name = parts[-1]
    else:
        name = parts[0]

    name = name.strip()
    if name in {".", ".."}:
        return None
    return name


def list_remote_files(session: requests.Session, dir_url: str, timeout_s: int = 60) -> List[str]:
    candidates = [
        f"{dir_url.rstrip('/') }/*?list",
        f"{dir_url.rstrip('/') }/?list",
        f"{dir_url.rstrip('/') }/"
    ]

    last_err = None
    for url in candidates:
        try:
            resp = session.get(url, timeout=timeout_s)
            if resp.status_code == 200:
                files: List[str] = []
                
                # Check for HTML content (directory index)
                if "<html" in resp.text.lower() or "<!doctype" in resp.text.lower():
                    # Parse links from HTML
                    for line in resp.text.splitlines():
                        m = re.search(r'href="([^"]+)"', line)
                        if m:
                            name = m.group(1)
                            # Filter out parent dirs, query params, absolute paths if needed
                            if name in ['../', './'] or name.startswith('?') or name.startswith('/'):
                                continue
                            # Remove trailing slash
                            files.append(name.rstrip('/'))
                    if files:
                        return files
                        
                for ln in resp.text.splitlines():
                    name = _extract_filename_from_list_line(ln)
                    if name:
                        files.append(name)
                
                if files:
                    return files
                    
            last_err = f"HTTP {resp.status_code}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"

    raise RuntimeError(f"Failed to list remote directory: {dir_url} ({last_err})")


def download_file(session: requests.Session, url: str, dest_path: Path, timeout_s: int = 600, retries: int = 3) -> Path:
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest_path.with_suffix(dest_path.suffix + ".part")

    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            with session.get(url, timeout=timeout_s, stream=True) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}")

                n = 0
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        n += len(chunk)

            if n <= 0:
                raise RuntimeError("Downloaded 0 bytes")

            tmp.replace(dest_path)
            return dest_path
        except Exception as e:
            last_exc = e
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            time.sleep(min(30, 2**attempt))

    raise RuntimeError(f"Failed to download after {retries} attempts: {url} ({type(last_exc).__name__}: {last_exc})")


def infer_date_from_np2_filename(path: Path) -> Optional[date]:
    m = re.search(r"(\d{8})(\d{4})?", path.name)
    if not m:
        return None
    ymd = m.group(1)
    try:
        return datetime.strptime(ymd, "%Y%m%d").date()
    except Exception:
        return None


def collect_np2_files(root: Path, start: date, end: date, max_files: int = 0) -> List[Path]:
    # Collect both .np2 and .npt files (CRD format)
    files_all = sorted(list(root.rglob("*.np2")) + list(root.rglob("*.npt")))
    selected: List[Path] = []
    for p in files_all:
        d = infer_date_from_np2_filename(p)
        if d is None:
            continue
        if start <= d <= end:
            selected.append(p)

    if max_files:
        selected = selected[:max_files]

    return selected


def parse_float(x: str) -> Optional[float]:
    try:
        if x.lower() == "na":
            return None
        return float(x)
    except Exception:
        return None


@dataclass
class CRDObs:
    epoch_utc: datetime
    station: str
    satellite: str
    tof_s: float
    obs_range_m: float
    elev_deg_reported: Optional[float]
    file_name: str


def iter_crd_observations(np2_path: Path) -> Iterable[CRDObs]:
    current_satellite: Optional[str] = None
    current_station: Optional[str] = None
    current_station_cdp: Optional[str] = None
    current_station_timescale: Optional[int] = None
    current_sysconfig_id: Optional[str] = None
    current_session_date: Optional[date] = None
    last_elev_deg: Optional[float] = None

    with open(np2_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            if not parts:
                continue

            tag = parts[0].lower()

            if tag == "h3" and len(parts) >= 2:
                current_satellite = parts[1]
                continue

            if tag == "h2" and len(parts) >= 3:
                # H2 <station_name> <cdp_pad_id> ...
                current_station = parts[1]
                last_elev_deg = None  # reset for new station
                try:
                    current_station_cdp = str(int(parts[2]))
                except Exception:
                    current_station_cdp = None
                try:
                    current_station_timescale = int(parts[5]) if len(parts) >= 6 else None
                except Exception:
                    current_station_timescale = None
                continue

            if tag == "h4" and len(parts) >= 5:
                # h4 1 YYYY MM DD HH MM SS YYYY MM DD HH MM SS ...
                last_elev_deg = None  # reset for new session
                try:
                    y = int(parts[2])
                    m = int(parts[3])
                    d = int(parts[4])
                    current_session_date = date(y, m, d)
                except Exception:
                    pass
                continue

            if tag == "c0" and len(parts) >= 4:
                # C0 format: C0 <version> <CDP_number> <station_code> ...
                # Extract CDP numeric code (column 2) for SLRF2020 matching
                # Keep alphanumeric code as fallback
                current_sysconfig_id = parts[3]
                continue

            if tag == "30" and len(parts) >= 4:
                # 30 sec_of_day azimuth elevation ...
                last_elev_deg = parse_float(parts[3])
                continue

            if tag != "11":
                continue

            if len(parts) < 3:
                continue

            if current_session_date is None:
                # Fallback to file date if session date missing
                fd = infer_date_from_np2_filename(np2_path)
                if fd is None:
                    continue
                current_session_date = fd

            sec_of_day = parse_float(parts[1])
            tof_s = parse_float(parts[2])  # CRD format: time-of-flight in SECONDS
            if sec_of_day is None or tof_s is None:
                continue

            obs_range_m = tof_s * C_M_S / 2.0

            elev_deg = last_elev_deg

            epoch = datetime(
                current_session_date.year,
                current_session_date.month,
                current_session_date.day,
                tzinfo=timezone.utc,
            ) + timedelta(seconds=float(sec_of_day))

            sat = normalize_satellite_name(current_satellite or "unknown")
            # Prioritize CDP numeric code for SLRF2020 matching, fallback to alphanumeric
            sta = current_station_cdp or (current_station or "unknown")

            yield CRDObs(
                epoch_utc=epoch,
                station=sta,
                satellite=sat,
                tof_s=float(tof_s),
                obs_range_m=float(obs_range_m),
                elev_deg_reported=elev_deg,
                file_name=np2_path.name,
            )


# --- Simple ECEF helpers ---

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


def ecef_to_lla(x: float, y: float, z: float) -> Tuple[float, float, float]:
    # Returns lat (rad), lon (rad), h (m). Iterative Bowring-like
    lon = math.atan2(y, x)
    p = math.sqrt(x * x + y * y)
    lat = math.atan2(z, p * (1.0 - _WGS84_E2))

    for _ in range(7):
        sin_lat = math.sin(lat)
        n = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
        h = p / math.cos(lat) - n
        lat_new = math.atan2(z, p * (1.0 - _WGS84_E2 * (n / (n + h))))
        if abs(lat_new - lat) < 1e-12:
            lat = lat_new
            break
        lat = lat_new

    sin_lat = math.sin(lat)
    n = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    h = p / math.cos(lat) - n
    return lat, lon, h


def ecef_to_enu_matrix(lat_rad: float, lon_rad: float) -> np.ndarray:
    slat = math.sin(lat_rad)
    clat = math.cos(lat_rad)
    slon = math.sin(lon_rad)
    clon = math.cos(lon_rad)

    # Rows: [E; N; U]
    return np.array(
        [
            [-slon, clon, 0.0],
            [-slat * clon, -slat * slon, clat],
            [clat * clon, clat * slon, slat],
        ],
        dtype=float,
    )


# --- SINEX station positions (SLRF2020) ---


def sinex_epoch_to_datetime(epoch: str) -> Optional[datetime]:
    # Common SINEX epoch representation: YY:DOY:SSSSS
    m = re.match(r"^(\d{2}):(\d{3}):(\d{5})$", epoch.strip())
    if not m:
        return None
    yy = int(m.group(1))
    doy = int(m.group(2))
    sec = int(m.group(3))
    year = 2000 + yy if yy <= 79 else 1900 + yy
    dt = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1, seconds=sec)
    return dt


@dataclass
class StationState:
    x_m: float
    y_m: float
    z_m: float
    vx_m_per_yr: float
    vy_m_per_yr: float
    vz_m_per_yr: float
    ref_epoch_utc: datetime


def load_ilrs_eccentricities(ecc_path: Path) -> Dict[str, List[Tuple[datetime, datetime, np.ndarray]]]:
    """Parse ILRS SITE/ECCENTRICITY (ecc_xyz.snx, gzip or plain text) into monument-to-SRP XYZ vectors."""
    ecc_map: Dict[str, List[Tuple[datetime, datetime, np.ndarray]]] = {}
    if not ecc_path.exists():
        return ecc_map
    raw = ecc_path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        text = gzip.decompress(raw).decode("utf-8", errors="ignore")
    else:
        text = raw.decode("utf-8", errors="ignore")

    in_ecc = False
    far_future = datetime(2099, 12, 31, tzinfo=timezone.utc)
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("+SITE/ECCENTRICITY"):
            in_ecc = True
            continue
        if s.startswith("-SITE/ECCENTRICITY"):
            break
        if not in_ecc or not s or s.startswith("*"):
            continue
        parts = s.split()
        if len(parts) < 10:
            continue
        code = parts[0]
        t_start = sinex_epoch_to_datetime(parts[4])
        if parts[5].startswith("00:000"):
            t_end = far_future
        else:
            t_end = sinex_epoch_to_datetime(parts[5]) or far_future
        if t_start is None or parts[6].upper() != "XYZ":
            continue
        try:
            dxyz = np.array([float(parts[7]), float(parts[8]), float(parts[9])], dtype=float)
        except ValueError:
            continue
        ecc_map.setdefault(code, []).append((t_start, t_end, dxyz))

    for code in ecc_map:
        ecc_map[code].sort(key=lambda item: item[0])
    return ecc_map


def lookup_station_eccentricity(
    ecc_map: Dict[str, List[Tuple[datetime, datetime, np.ndarray]]],
    sta_code: str,
    epoch: datetime,
) -> np.ndarray:
    """Return monument-to-SRP XYZ eccentricity vector (m) active at epoch."""
    entries = ecc_map.get(sta_code)
    if not entries:
        return np.zeros(3, dtype=float)
    for t_start, t_end, dxyz in entries:
        if t_start <= epoch <= t_end:
            return dxyz
    return entries[-1][2]


def build_station_code_mapping(sinex_path: Path) -> Dict[str, str]:
    """
    Build mapping from CRD alphanumeric station codes to SINEX numeric CDP codes.
    Parses SITE/ID block from ILRS Data Handling File or SLRF2020 SINEX.
    
    SINEX SITE/ID format (fixed columns):
    Columns 1-6: CDP numeric code (e.g., "7396")
    Columns 30-50: Station description containing abbreviations
    
    Returns: dict mapping lowercase alphanumeric codes to numeric CDP codes.
    """
    # Legacy station code mappings for obsolete CDP codes
    # These stations were replaced/renumbered in SLRF2020
    mapping = {
        "532": "7821",  # Shanghai Observatory (old) -> Shanghai SO FIXED (SLRF2020)
        "shao": "7821", # Shanghai Observatory alphanumeric code
    }
    opener = gzip.open if sinex_path.suffix == ".gz" else open
    
    with opener(sinex_path, "rt", encoding="utf-8", errors="replace") as f:
        in_site_id = False
        for line in f:
            if line.startswith("+SITE/ID"):
                in_site_id = True
                continue
            if line.startswith("-SITE/ID"):
                break
            if not in_site_id or line.startswith("*") or not line.strip():
                continue
            
            # Extract CDP code (first field, columns 1-6)
            parts = line.split()
            if len(parts) < 5:
                continue
            
            numeric_code = parts[0]
            
            # Extract station description (columns ~30-50)
            # Format: "Station_Name ABBREVIATION FIXED/QUASAR/etc"
            if len(line) > 30:
                desc = line[30:60].strip()
                # Split description into words
                words = desc.split()
                
                for word in words:
                    # Clean and normalize
                    clean = word.strip('.,;:').lower()
                    
                    # Skip common non-station identifiers
                    if clean in ['fixed', 'quasar', 'a', 'l', 'p', 'so', 'gdr', 'kiev', 
                                  'lviv', 'mdn', 'mdn2', 'kom', 'sim', 'mdvs', 'altl',
                                  'riga', 'arkl', 'bail', 'irkl', 'crimea', 'cuba',
                                  'tlrs-1', 'tlrs-2', 'tlrs-3', 'tlrs-4', 'mtlrs-1',
                                  'moblas-1', 'moblas-2', 'moblas-3', 'moblas-4',
                                  'moblas-5', 'moblas-6', 'moblas-7', 'moblas-8']:
                        continue
                    
                    # Valid station codes are typically 3-8 characters
                    if clean and 3 <= len(clean) <= 8:
                        # Map alphanumeric code to numeric CDP code
                        # Don't overwrite existing mappings (first occurrence wins)
                        if clean not in mapping:
                            mapping[clean] = numeric_code
    
    return mapping


def load_slrf2020_station_states(sinex_path: Path) -> Dict[str, StationState]:
    stations: Dict[str, Dict[str, Tuple[float, datetime]]] = {}

    in_est = False
    opener = gzip.open if sinex_path.suffix == ".gz" else open
    with opener(sinex_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("+SOLUTION/ESTIMATE"):
                in_est = True
                continue
            if line.startswith("-SOLUTION/ESTIMATE"):
                in_est = False
                continue
            if not in_est:
                continue
            if not line.strip() or line.startswith("*"):
                continue

            # SINEX estimate lines are fixed-format; split is OK for our needs.
            parts = line.split()
            if len(parts) < 9:
                continue

            param = parts[1].upper()
            site = parts[2].lower()
            epoch = parts[5]
            value = parts[8]

            if param not in {"STAX", "STAY", "STAZ", "VELX", "VELY", "VELZ"}:
                continue

            v = parse_float(value)
            if v is None:
                continue

            dt = sinex_epoch_to_datetime(epoch)
            if dt is None:
                continue

            if site not in stations:
                stations[site] = {}

            # Keep the most recent reference epoch for each parameter
            prev = stations[site].get(param)
            if prev is None or dt > prev[1]:
                stations[site][param] = (float(v), dt)

    out: Dict[str, StationState] = {}
    for site, params in stations.items():
        if not all(k in params for k in ["STAX", "STAY", "STAZ"]):
            continue

        ref_epoch = params["STAX"][1]
        x = params["STAX"][0]
        y = params["STAY"][0]
        z = params["STAZ"][0]

        vx = params.get("VELX", (0.0, ref_epoch))[0]
        vy = params.get("VELY", (0.0, ref_epoch))[0]
        vz = params.get("VELZ", (0.0, ref_epoch))[0]

        out[site] = StationState(
            x_m=x,
            y_m=y,
            z_m=z,
            vx_m_per_yr=vx,
            vy_m_per_yr=vy,
            vz_m_per_yr=vz,
            ref_epoch_utc=ref_epoch,
        )

    return out


def propagate_station(state: StationState, t: datetime) -> np.ndarray:
    dt_sec = (t - state.ref_epoch_utc).total_seconds()
    dt_yr = dt_sec / (365.25 * 86400.0)
    return np.array(
        [
            state.x_m + state.vx_m_per_yr * dt_yr,
            state.y_m + state.vy_m_per_yr * dt_yr,
            state.z_m + state.vz_m_per_yr * dt_yr,
        ],
        dtype=float,
    )


# --- Orbit parsing (CPF predictions or SP3 precise orbits) ---


@dataclass
class SatelliteEphemeris:
    """Satellite ephemeris from CPF (predicted) or SP3 (precise) orbits."""
    epochs: np.ndarray  # unix seconds float
    pos_m: np.ndarray  # shape (n,3)
    source: str  # 'cpf' or 'sp3'
    vel_m_per_s: Optional[np.ndarray] = None  # shape (n,3), if present (SP3 'V' records)


def parse_sp3_positions(sp3_path: Path, sat_id: Optional[str] = None) -> SatelliteEphemeris:
    """
    Parse SP3 precise orbit file (ILRS standard format).
    SP3 format: Position records start with 'P' followed by satellite ID and XYZ coordinates.
    Epoch records start with '*' followed by date/time.
    
    Args:
        sp3_path: Path to SP3 file
        sat_id: Satellite ID to extract (e.g., 'L51' for LAGEOS-1, 'L52' for LAGEOS-2).
                If None, extracts the first satellite found.
    
    Returns ephemeris with ~1-2 cm accuracy for LAGEOS.
    """
    epochs: List[float] = []
    pos: List[List[float]] = []
    vel: List[Optional[List[float]]] = []
    current_epoch_unix: Optional[float] = None
    detected_sat_id: Optional[str] = None
    
    opener = gzip.open if sp3_path.suffix == '.gz' else open
    
    with opener(sp3_path, 'rt', encoding='utf-8', errors='replace') as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            
            # Epoch record: * YYYY MM DD HH MM SS.SSSSSSSS
            if s.startswith('*'):
                parts = s.split()
                if len(parts) >= 7:
                    try:
                        year = int(parts[1])
                        month = int(parts[2])
                        day = int(parts[3])
                        hour = int(parts[4])
                        minute = int(parts[5])
                        second = float(parts[6])
                        
                        # Handle malformed SP3 epochs where minute=60 (should roll to next hour)
                        if minute >= 60:
                            hour += minute // 60
                            minute = minute % 60
                        if hour >= 24:
                            day += hour // 24
                            hour = hour % 24
                        
                        epoch = datetime(year, month, day, hour, minute, int(second), tzinfo=timezone.utc)
                        epoch += timedelta(seconds=second - int(second))
                        current_epoch_unix = epoch.timestamp()
                    except Exception:
                        continue
            
            # Position record: P<SAT_ID> X Y Z CLOCK
            # Example: PL51 -6259769.495  9366893.831  4906622.372    123.456789
            # Satellite IDs: L51=LAGEOS-1, L52=LAGEOS-2
            elif s.startswith('P') and current_epoch_unix is not None:
                # Extract satellite ID (characters 1-4, e.g., "L51 ")
                record_sat_id = s[1:4].strip()
                
                # Auto-detect satellite ID from first record if not specified
                if sat_id is None and detected_sat_id is None:
                    detected_sat_id = record_sat_id
                    logger.info(f"SP3 auto-detected satellite ID: {detected_sat_id}")
                
                # Filter by satellite ID
                target_sat_id = sat_id if sat_id is not None else detected_sat_id
                if record_sat_id != target_sat_id:
                    continue
                
                parts = s.split()
                if len(parts) >= 4:
                    try:
                        # SP3 positions are in km, convert to meters
                        x = float(parts[1]) * 1000.0
                        y = float(parts[2]) * 1000.0
                        z = float(parts[3]) * 1000.0

                        # Some SP3 files can contain repeated epochs.
                        # Ensure epochs are strictly unique to support interpolation.
                        if epochs and abs(current_epoch_unix - epochs[-1]) < 1e-6:
                            pos[-1] = [x, y, z]
                            vel[-1] = None
                        else:
                            epochs.append(current_epoch_unix)
                            pos.append([x, y, z])
                            vel.append(None)
                    except Exception:
                        continue

            # Velocity record: V<SAT_ID> X Y Z CLOCK_RATE
            # Example: VL51  -9659.511893 -30055.311193 -51948.510855
            # In SP3-c, velocities are given in 10^-4 km/s (i.e., 0.1 m/s) for X,Y,Z.
            # (This matches typical magnitudes of a few*10^4 -> a few km/s.)
            elif s.startswith('V') and current_epoch_unix is not None:
                record_sat_id = s[1:4].strip()
                target_sat_id = sat_id if sat_id is not None else detected_sat_id
                if target_sat_id is None:
                    # If we haven't seen a position record yet, we can't reliably bind this.
                    continue
                if record_sat_id != target_sat_id:
                    continue
                parts = s.split()
                if len(parts) >= 4 and epochs and abs(current_epoch_unix - epochs[-1]) < 1e-6:
                    try:
                        vx = float(parts[1]) * 0.1
                        vy = float(parts[2]) * 0.1
                        vz = float(parts[3]) * 0.1
                        vel[-1] = [vx, vy, vz]
                    except Exception:
                        continue
    
    if not epochs:
        raise RuntimeError(f"No position records parsed from SP3: {sp3_path}")

    # Fill missing intermediate epochs (some ILRS SP3 have occasional 2*dt gaps).
    # This avoids interpolation overshoot from uneven time spacing.
    if len(epochs) >= 4:
        dts = np.diff(np.array(epochs, dtype=float))
        dt_med = float(np.median(dts)) if len(dts) else 0.0
        if dt_med > 0:
            e_out: List[float] = [epochs[0]]
            p_out: List[List[float]] = [pos[0]]
            v_out: List[Optional[List[float]]] = [vel[0]]
            for i in range(1, len(epochs)):
                e_prev = e_out[-1]
                p_prev = np.array(p_out[-1], dtype=float)
                v_prev = v_out[-1]
                e_next = epochs[i]
                p_next = np.array(pos[i], dtype=float)
                v_next = vel[i]
                gap = e_next - e_prev
                if gap > 1.5 * dt_med and gap < 10.0 * dt_med:
                    steps = int(round(gap / dt_med))
                    if steps >= 2:
                        for j in range(1, steps):
                            ej = e_prev + j * dt_med
                            u = (ej - e_prev) / (e_next - e_prev)

                            # Prefer a smooth cubic Hermite fill using neighbor points
                            # (fallback to linear if neighbors unavailable).
                            if 2 <= i < (len(epochs) - 1):
                                e_before = epochs[i - 2]
                                p_before = np.array(pos[i - 2], dtype=float)
                                e_after = epochs[i + 1]
                                p_after = np.array(pos[i + 1], dtype=float)

                                v0 = (p_next - p_before) / (e_next - e_before)
                                v1 = (p_after - p_prev) / (e_after - e_prev)
                                dt = (e_next - e_prev)

                                u2 = u * u
                                u3 = u2 * u
                                h00 = 2.0 * u3 - 3.0 * u2 + 1.0
                                h10 = u3 - 2.0 * u2 + u
                                h01 = -2.0 * u3 + 3.0 * u2
                                h11 = u3 - u2
                                pj = h00 * p_prev + h10 * (dt * v0) + h01 * p_next + h11 * (dt * v1)
                            else:
                                pj = (1.0 - u) * p_prev + u * p_next
                            if v_prev is not None and v_next is not None:
                                vj = (1.0 - u) * np.array(v_prev, dtype=float) + u * np.array(v_next, dtype=float)
                                vj_out: Optional[List[float]] = [float(vj[0]), float(vj[1]), float(vj[2])]
                            else:
                                vj_out = None
                            e_out.append(float(ej))
                            p_out.append([float(pj[0]), float(pj[1]), float(pj[2])])
                            v_out.append(vj_out)
                e_out.append(float(e_next))
                p_out.append([float(p_next[0]), float(p_next[1]), float(p_next[2])])
                v_out.append(v_next)

            epochs = e_out
            pos = p_out
            vel = v_out
    
    return SatelliteEphemeris(
        epochs=np.array(epochs, dtype=float),
        pos_m=np.array(pos, dtype=float),
        source='sp3',
        vel_m_per_s=(
            np.array(vel, dtype=float)
            if vel and all(vv is not None for vv in vel)
            else None
        ),
    )


def parse_cpf_positions(cpf_path: Path) -> SatelliteEphemeris:
    epochs: List[float] = []
    pos: List[List[float]] = []

    with open(cpf_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            parts = s.split()
            if not parts:
                continue

            # CPF data record types are numeric; position records are typically type 10.
            if parts[0] != "10":
                continue

            # CPF v2 Record 10 format:
            # 10 Direction MJD Seconds LeapSec X Y Z
            # Example: 10 0 61032 0.00000 0 -5834072.853 -4278955.326 -3106022.413

            try:
                # Check if it looks like the YYYY MM DD format (old v1 or alternate v2)
                # Or MJD format (standard v2)
                
                # Heuristic: MJD is typically 5 digits (e.g. 59000), Year is 4 digits (2024)
                p2 = float(parts[2])

                if p2 > 30000: # MJD format
                    mjd = int(p2)
                    sec_of_day = float(parts[3])
                    # MJD 40587 = 1970-01-01
                    t_unix = (mjd - 40587) * 86400.0 + sec_of_day
                    
                    x = float(parts[5])
                    yv = float(parts[6])
                    z = float(parts[7])
                else:
                    # YYYY MM DD HH MM SS format
                    y = int(parts[1])
                    mo = int(parts[2])
                    d = int(parts[3])
                    hh = int(parts[4])
                    mm = int(parts[5])
                    ss = float(parts[6])
                    
                    epoch = datetime(y, mo, d, hh, mm, int(ss), tzinfo=timezone.utc) + timedelta(seconds=ss - int(ss))
                    t_unix = epoch.timestamp()
                    
                    x = float(parts[7])
                    yv = float(parts[8])
                    z = float(parts[9])

            except Exception:
                continue

            # Units heuristic: CPF positions are typically in meters
            # LAGEOS orbital radius ~12 million meters from Earth center
            # If values are < 50,000 (typical km range), assume km and convert to meters
            scale = 1000.0 if max(abs(x), abs(yv), abs(z)) < 50000.0 else 1.0
            epochs.append(t_unix)
            pos.append([x * scale, yv * scale, z * scale])

    if not epochs:
        raise RuntimeError(f"No position records parsed from CPF: {cpf_path}")

    return SatelliteEphemeris(
        epochs=np.array(epochs, dtype=float),
        pos_m=np.array(pos, dtype=float),
        source='cpf'
    )


def interp_lagrange12_many(
    eph: SatelliteEphemeris, t_unix: np.ndarray, derivative: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized 12-point (degree-11) Lagrange SP3 interpolator (IERS standard)."""
    t_arr = np.asarray(t_unix, dtype=np.float64)
    if derivative:
        dt_fd = 0.05
        p_hi, ok_hi = interp_lagrange12_many(eph, t_arr + dt_fd, derivative=False)
        p_lo, ok_lo = interp_lagrange12_many(eph, t_arr - dt_fd, derivative=False)
        return (p_hi - p_lo) / (2.0 * dt_fd), (ok_hi & ok_lo)

    t = eph.epochs
    p = eph.pos_m
    n = len(t)
    N = len(t_arr)
    ans = np.full((N, 3), np.nan, dtype=np.float64)
    if n < 2 or N == 0:
        return ans, np.zeros(N, dtype=bool)

    idx = np.searchsorted(t, t_arr)
    valid = (t_arr >= t[0] - 1e-6) & (t_arr <= t[-1] + 1e-6)
    idx_c = np.clip(idx, 1, n - 1)
    dt_brk = t[idx_c] - t[idx_c - 1]
    valid &= (dt_brk > 0.0) & (dt_brk <= 1800.0)

    m_pts = min(12, n)
    half = m_pts // 2
    s0 = np.clip(idx_c - half, 0, n - m_pts)
    offsets = np.arange(m_pts, dtype=np.int64)[None, :]

    valid_idx = np.flatnonzero(valid)
    chunk = 20000
    for a in range(0, len(valid_idx), chunk):
        sel = valid_idx[a : a + chunk]
        st = s0[sel][:, None] + offsets  # (M, m_pts)
        ts = t[st]  # (M, m_pts)
        max_gap = np.max(np.diff(ts, axis=1), axis=1)
        ok_chunk = max_gap <= 1800.0
        if not np.any(ok_chunk):
            valid[sel] = False
            continue
        valid[sel[~ok_chunk]] = False
        sel_ok = sel[ok_chunk]
        ts = ts[ok_chunk]
        ps = p[st[ok_chunk]]  # (M_ok, m_pts, 3)
        tq = t_arr[sel_ok][:, None]  # (M_ok, 1)

        diffs = tq - ts  # (M_ok, m_pts)
        # Pairwise knot differences ts[:, j, None] - ts[:, None, k]
        pair_diff = ts[:, :, None] - ts[:, None, :]
        eye_mask = np.eye(m_pts, dtype=bool)[None, :, :]
        pair_diff = np.where(eye_mask, 1.0, pair_diff)
        denoms = np.prod(pair_diff, axis=2)  # (M_ok, m_pts)

        # Numerator for each j: prod_{k != j} (tq - ts_k)
        diff_mat = np.broadcast_to(diffs[:, None, :], (len(sel_ok), m_pts, m_pts)).copy()
        diff_mat[np.broadcast_to(eye_mask, diff_mat.shape)] = 1.0
        nums = np.prod(diff_mat, axis=2)  # (M_ok, m_pts)
        weights = nums / denoms  # (M_ok, m_pts)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            ans[sel_ok] = np.einsum("mj,mjc->mc", weights, ps)
    valid &= np.all(np.isfinite(ans), axis=1)
    return ans, valid


def interp_sat_pos(eph: SatelliteEphemeris, t_unix: float) -> Optional[np.ndarray]:
    # Reject out-of-coverage epochs rather than clamping to endpoints (#93).
    # Always use IERS-standard 12-point (degree-11) Lagrange interpolation on SP3
    # positions; 2-point cubic Hermite on 15-minute SP3 knots induces 0.43 m to
    # 37.2 m radial midpoint oscillation across LAGEOS, LARES, and Etalon.
    t = eph.epochs
    p = eph.pos_m

    n = len(t)
    if n < 2:
        return None

    if t_unix < t[0] or t_unix > t[-1]:
        return None

    idx = int(np.searchsorted(t, t_unix))
    if idx == 0:
        return p[0].copy() if abs(t_unix - t[0]) < 1e-6 else None
    if idx >= n:
        return p[-1].copy() if abs(t_unix - t[-1]) < 1e-6 else None

    i1 = idx - 1
    i2 = idx
    t1, t2 = float(t[i1]), float(t[i2])
    dt = t2 - t1
    if dt <= 0.0:
        return p[i1].copy()
    # Reject observations spanning large ephemeris gaps (> 1800 s)
    if dt > 1800.0:
        return None

    # 12-point (degree-11) Lagrange polynomial interpolation on local stencil (IERS SP3 standard)
    m_pts = min(12, n)
    half = m_pts // 2
    s0 = max(0, min(idx - half, n - m_pts))
    s1 = s0 + m_pts
    ts = t[s0:s1]
    ps = p[s0:s1]
    # Check stencil continuity (no internal gap > 1800 s)
    if np.max(np.diff(ts)) > 1800.0:
        return None

    # Exact hit on a knot
    diffs = t_unix - ts
    zero_idx = np.where(np.abs(diffs) < 1e-9)[0]
    if len(zero_idx) > 0:
        return ps[int(zero_idx[0])].copy()

    # Standard Lagrange basis weights L_j(t_unix)
    out = np.zeros(3, dtype=float)
    for j in range(m_pts):
        denom = np.prod(ts[j] - np.delete(ts, j))
        if abs(denom) < 1e-30:
            continue
        lj = np.prod(np.delete(diffs, j)) / denom
        out += lj * ps[j]
    return out


def compute_elevation_deg(sta_ecef_m: np.ndarray, sat_ecef_m: np.ndarray) -> float:
    lat, lon, _h = ecef_to_lla(float(sta_ecef_m[0]), float(sta_ecef_m[1]), float(sta_ecef_m[2]))
    r_enu = ecef_to_enu_matrix(lat, lon)
    los = sat_ecef_m - sta_ecef_m
    enu = r_enu @ los
    e, n, u = float(enu[0]), float(enu[1]), float(enu[2])
    horiz = math.sqrt(e * e + n * n)
    return math.degrees(math.atan2(u, horiz))


def compute_tropospheric_delay_m(elev_deg: float, lat_deg: float, height_m: float) -> float:
    """
    Compute two-way tropospheric delay using Marini-Murray model.
    
    Reference: Marini & Murray (1973), Correction of laser range tracking data
               for atmospheric refraction at elevations above 10 degrees.
    
    Args:
        elev_deg: Elevation angle in degrees
        lat_deg: Station geodetic latitude in degrees
        height_m: Station height above ellipsoid in meters
    
    Returns:
        Two-way tropospheric delay in meters (to be SUBTRACTED from observed range)
    """
    if elev_deg < 2.0:
        elev_deg = 2.0  # Avoid numerical issues at very low elevations
    
    elev_rad = math.radians(elev_deg)
    lat_rad = math.radians(lat_deg)
    height_km = height_m / 1000.0
    
    # Standard atmosphere pressure at station height (mbar)
    P = 1013.25 * math.exp(-height_km / 8.5)
    
    # Optical (532 nm) hydrostatic zenith delay (Mendes & Pavlis 2004 / Marini-Murray)
    # 0.002416579 m/hPa at 532 nm (vs 0.002277 m/hPa for radio/GNSS)
    f_lat = 1.0 - 0.00266 * math.cos(2 * lat_rad) - 0.00028 * height_km
    zenith_delay = 0.002416579 * P / f_lat
    
    # Mapping function (Marini-Murray)
    sin_e = math.sin(elev_rad)
    tan_e = math.tan(elev_rad) if elev_deg < 89.9 else 1e10
    
    # Mapping function
    mapping = 1.0 / (sin_e + 0.00143 / (tan_e + 0.0455))
    
    # Two-way delay (laser goes up and back)
    return 2.0 * zenith_delay * mapping


# Official ILRS satellite center-of-mass corrections (meters):
# retroreflector optical array offset from satellite center of mass.
LAGEOS_COM_CORRECTION_M = {
    'lageos1': 0.251,  # 251 mm (ILRS standard)
    'lageos2': 0.251,  # 251 mm (ILRS standard)
    'etalon1': 0.576,  # 576 mm (ILRS standard spherical Etalon CoM)
    'etalon2': 0.576,  # 576 mm (ILRS standard spherical Etalon CoM)
    'lares': 0.133,    # 133 mm (ILRS standard LARES CoM)
    'lares2': 0.133,   # 133 mm (ILRS standard LARES-2 CoM)
}
SAT_COM_OFFSET_M = LAGEOS_COM_CORRECTION_M


def load_ncep_pressure_interpolators(parquet_path: Optional[Path] = None) -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    """Load 6-hourly NCEP station pressures for orography-free fractional synoptic
    barometric tropospheric correction:
        tropo_corrected = tropo_std * (P_ncep(t) / mean(P_ncep_station)).
    """
    if parquet_path is None:
        parquet_path = PROJECT_ROOT / "data" / "nwm" / "ncep_pressure_per_station.parquet"
    if not parquet_path.exists():
        return {}
    pdf = pd.read_parquet(parquet_path)
    idx_ts = pd.to_datetime(pdf.index, utc=True).to_numpy(dtype="datetime64[us]").astype("int64") / 1e6
    order = np.argsort(idx_ts)
    t_grid = idx_ts[order]
    out: Dict[str, Tuple[np.ndarray, np.ndarray, float]] = {}
    for col in pdf.columns:
        vals = pdf[col].to_numpy(dtype=np.float64)[order]
        fin = np.isfinite(vals) & (vals > 200.0)
        if np.sum(fin) >= 10:
            t_s = t_grid[fin]
            v_s = vals[fin]
            out[str(col).strip()] = (t_s, v_s, float(np.mean(v_s)))
    return out


def compute_sun_moon_positions(epoch: datetime) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute approximate Sun and Moon positions in GCRS (geocentric).
    Uses simplified analytical ephemerides sufficient for solid Earth tide calculations.
    
    Returns:
        (sun_gcrs_m, moon_gcrs_m): Position vectors in meters
    """
    # Julian date
    jd = (epoch - datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)).total_seconds() / 86400.0 + 2451545.0
    T = (jd - 2451545.0) / 36525.0  # Julian centuries from J2000
    
    # Sun position (simplified)
    # Mean longitude of Sun
    L0 = math.radians(280.46646 + 36000.76983 * T)
    # Mean anomaly of Sun
    M = math.radians(357.52911 + 35999.05029 * T)
    # Equation of center
    C = math.radians((1.914602 - 0.004817 * T) * math.sin(M) + 0.019993 * math.sin(2 * M))
    # True longitude
    sun_lon = L0 + C
    # Obliquity of ecliptic
    eps = math.radians(23.439291 - 0.0130042 * T)
    # Distance (AU)
    sun_r_au = 1.000001018 * (1 - 0.016708634 * math.cos(M))
    AU_M = 149597870700.0  # meters per AU
    sun_r_m = sun_r_au * AU_M
    
    # Convert to GCRS
    sun_x = sun_r_m * math.cos(sun_lon)
    sun_y = sun_r_m * math.sin(sun_lon) * math.cos(eps)
    sun_z = sun_r_m * math.sin(sun_lon) * math.sin(eps)
    sun_gcrs = np.array([sun_x, sun_y, sun_z])
    
    # Moon position (simplified Brown theory)
    # Mean longitude of Moon
    Lm = math.radians(218.3165 + 481267.8813 * T)
    # Mean anomaly of Moon
    Mm = math.radians(134.9634 + 477198.8675 * T)
    # Mean elongation
    D = math.radians(297.8502 + 445267.1115 * T)
    # Argument of latitude
    F = math.radians(93.2721 + 483202.0175 * T)
    
    # Longitude correction
    dL = 6.289 * math.sin(Mm) - 1.274 * math.sin(2*D - Mm) + 0.658 * math.sin(2*D)
    moon_lon = Lm + math.radians(dL)
    
    # Latitude
    moon_lat = math.radians(5.128 * math.sin(F))
    
    # Distance (km)
    moon_r_km = 385000.56 - 20905.355 * math.cos(Mm)
    moon_r_m = moon_r_km * 1000.0
    
    # Convert to GCRS
    moon_x = moon_r_m * math.cos(moon_lat) * math.cos(moon_lon)
    moon_y = moon_r_m * math.cos(moon_lat) * math.sin(moon_lon) * math.cos(eps) - moon_r_m * math.sin(moon_lat) * math.sin(eps)
    moon_z = moon_r_m * math.cos(moon_lat) * math.sin(moon_lon) * math.sin(eps) + moon_r_m * math.sin(moon_lat) * math.cos(eps)
    moon_gcrs = np.array([moon_x, moon_y, moon_z])
    
    return sun_gcrs, moon_gcrs


def compute_solid_earth_tide_displacement(sta_ecef: np.ndarray, epoch: datetime) -> np.ndarray:
    """
    Compute solid Earth tide displacement at a station.
    Uses IERS 2010 conventions (simplified degree-2 terms).
    
    The displacement is primarily vertical (radial) with smaller horizontal components.
    Typical magnitude: 20-50 mm radial, 10-30 mm horizontal.
    
    Args:
        sta_ecef: Station ECEF coordinates in meters
        epoch: Observation epoch (UTC)
    
    Returns:
        Displacement vector in ECEF (meters) to be ADDED to nominal station position
    """
    # Love and Shida numbers (degree 2)
    h2 = 0.6078  # Vertical Love number
    l2 = 0.0847  # Horizontal Shida number
    
    # Gravitational constants
    GM_SUN = 1.32712440018e20  # m^3/s^2
    GM_MOON = 4.902800066e12   # m^3/s^2
    GM_EARTH = 3.986004418e14  # m^3/s^2
    RE = 6378136.6  # Earth equatorial radius (m)
    
    # Get Sun and Moon positions in GCRS and rotate into Earth-fixed ECEF (ITRS)
    # via the IAU 2000 Earth Rotation Angle (ERA) before dotting with sta_ecef (#98).
    sun_gcrs, moon_gcrs = compute_sun_moon_positions(epoch)
    jd_ut1 = (epoch - datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)).total_seconds() / 86400.0 + 2451545.0
    era_rad = 2.0 * math.pi * (0.7790572732640 + 1.00273781191135448 * (jd_ut1 - 2451545.0))
    cos_era = math.cos(era_rad)
    sin_era = math.sin(era_rad)

    def _gcrs_to_ecef(v_gcrs: np.ndarray) -> np.ndarray:
        return np.array([
            cos_era * v_gcrs[0] + sin_era * v_gcrs[1],
            -sin_era * v_gcrs[0] + cos_era * v_gcrs[1],
            v_gcrs[2],
        ], dtype=float)

    sun_ecef = _gcrs_to_ecef(sun_gcrs)
    moon_ecef = _gcrs_to_ecef(moon_gcrs)

    # Station unit vector in ECEF
    sta_unit = sta_ecef / np.linalg.norm(sta_ecef)

    displacement = np.zeros(3)

    for body_pos, gm_body in [(sun_ecef, GM_SUN), (moon_ecef, GM_MOON)]:
        r_body = np.linalg.norm(body_pos)
        body_unit = body_pos / r_body
        
        # Cosine of angle between station direction and body direction
        cos_psi = np.dot(sta_unit, body_unit)
        
        # IERS 2010 Eq 7.5 - degree-2 solid tide
        # Factor = (GM_j/GM_E) * (R_E/r_j)^3 * R_E
        factor = (gm_body / GM_EARTH) * (RE / r_body)**3 * RE
        
        # Radial displacement
        dr = factor * h2 * (1.5 * cos_psi**2 - 0.5)
        
        # Transverse displacement (in plane containing station and body)
        sin_psi = math.sqrt(1.0 - cos_psi**2) if abs(cos_psi) < 0.9999 else 0.0
        dt = factor * 3.0 * l2 * cos_psi * sin_psi
        
        # Direction of transverse component
        transverse_dir = body_unit - cos_psi * sta_unit
        tn = np.linalg.norm(transverse_dir)
        if tn > 1e-10:
            transverse_dir = transverse_dir / tn
        else:
            transverse_dir = np.zeros(3)
        
        displacement += dr * sta_unit + dt * transverse_dir
    
    return displacement


def compute_ocean_loading_displacement(sta_ecef: np.ndarray, epoch: datetime) -> np.ndarray:
    """
    Ocean tide loading displacement at a station.
    Because station-specific IERS/FES ocean-loading harmonics are not bundled in
    this repository, omit synthetic globally-uniform sinusoids so artificial
    diurnal/semidiurnal periodicities are not injected into the 10-500 uHz band (#98).
    """
    return np.zeros(3, dtype=float)


def compute_shapiro_delay_m(sta_ecef: np.ndarray, sat_ecef: np.ndarray) -> float:
    """
    Compute Shapiro relativistic delay for the laser signal path.
    
    The Shapiro delay is the extra time taken by light passing through
    a gravitational field. For Earth's gravity, this is typically 1-2 cm
    for LAGEOS ranges.
    
    Formula: Δρ = (2 GM/c²) ln[(r_sta + r_sat + ρ) / (r_sta + r_sat - ρ)]
    
    Args:
        sta_ecef: Station ECEF coordinates (meters)
        sat_ecef: Satellite ECEF coordinates at bounce time (meters)
    
    Returns:
        One-way Shapiro delay in meters (multiply by 2 for two-way)
    """
    GM_EARTH = 3.986004418e14  # m^3/s^2
    
    r_sta = np.linalg.norm(sta_ecef)
    r_sat = np.linalg.norm(sat_ecef)
    rho = np.linalg.norm(sat_ecef - sta_ecef)
    
    # Shapiro delay formula
    numerator = r_sta + r_sat + rho
    denominator = r_sta + r_sat - rho
    
    if denominator <= 0:
        return 0.0
    
    shapiro_m = (2.0 * GM_EARTH / (C_M_S * C_M_S)) * math.log(numerator / denominator)
    
    return shapiro_m


def select_slrf2020_sinex_filename(files: List[str]) -> Optional[str]:
    """Pick the best SLRF2020 SINEX filename from a CDDIS directory listing."""
    sinex = [f for f in files if f.lower().endswith((".snx", ".snx.gz"))]
    if not sinex:
        return None

    # Prefer explicit SLRF2020 products over generic ILRS data handling files.
    slrf = [f for f in sinex if "slrf2020" in f.lower()]
    if slrf:
        return sorted(slrf)[-1]

    # Fallback: some archives may use different casing or naming; keep a conservative fallback.
    slrf_like = [f for f in sinex if "slrf" in f.lower() and "2020" in f.lower()]
    if slrf_like:
        return sorted(slrf_like)[-1]

    return None


def select_sp3_file_for_satellite(session: requests.Session, sat: str, start_date: datetime, end_date: datetime, cache_dir: Path) -> Optional[Path]:
    """
    Find SP3 precise orbit file for a given satellite and date range.
    First checks local cache, then downloads from CDDIS if needed.
    SP3 files are organized by week: YYMMDD corresponds to the Saturday of that week.
    Each file covers ~7 days, so one file typically covers multiple observation days.
    
    For date ranges >7 days, collects ALL overlapping SP3 files and merges them.
    
    Returns path to merged SP3 file, or None if not found.
    """
    base = "https://cddis.nasa.gov/archive/slr/products/orbits"
    sat_lower = sat.lower()
    sat_cache = cache_dir / sat_lower
    
    # Check for a previously-merged pickle file covering this exact date range.
    # This is the fast path for re-runs: the merged file was created by a prior
    # download+merge pass and covers the full requested window.
    merged_pkl = sat_cache / f"merged_v2_{sat_lower}_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.pkl"
    if merged_pkl.exists():
        logger.info(f"SP3 merged cache hit: {merged_pkl.name}")
        return merged_pkl

    # Download SP3 files for ALL weeks overlapping the date range
    # SP3 files are organized by week (Saturday YYMMDD), each covering ~7 days.
    # For a full year, we need ~52 weekly files merged together.
    download_count = 0
    # Iterate week-by-week from 14 days before start to 7 days after end
    total_days = (end_date - start_date).days + 1
    scan_start = start_date - timedelta(days=14)
    scan_end = end_date + timedelta(days=7)
    current = scan_start
    while current <= scan_end:
        # Find the Saturday that starts the week containing current
        days_since_saturday = (current.weekday() - 5) % 7
        saturday = current - timedelta(days=days_since_saturday)
        week_str = saturday.strftime("%y%m%d")
        week_dir = sat_cache / week_str

        # Skip if we already have files for this week in cache
        existing = list(week_dir.glob("*.sp3*")) if week_dir.exists() else []
        if not existing:
            year_str = saturday.strftime("%Y")
            candidate_dirs = [
                f"{base}/TRF/{sat_lower}/{year_str}/{week_str}/",
                f"{base}/rapid/{sat_lower}/{year_str}/{week_str}/",
                f"{base}/{sat_lower}/{week_str}/",
            ]
            for remote_dir in candidate_dirs:
                try:
                    files = list_remote_files(session, remote_dir)
                    sp3_files = [f for f in files if '.sp3' in f.lower()]
                    if not sp3_files:
                        continue
                    ilrs_files = [f for f in sp3_files if 'ilrsa' in f.lower() or 'ilrsb' in f.lower()]
                    chosen = sorted(ilrs_files)[-1] if ilrs_files else sorted(sp3_files)[-1]
                    url = remote_dir.rstrip("/") + "/" + chosen
                    dest = cache_dir / sat_lower / week_str / chosen
                    try:
                        download_file(session, url, dest)
                        download_count += 1
                        break
                    except Exception as e:
                        logger.debug(f"Failed to download SP3 {chosen}: {type(e).__name__}: {e}")
                except Exception:
                    continue

        # Move to next week
        current = saturday + timedelta(days=7)

    if download_count > 0:
        logger.info(f"SP3 downloaded {download_count} weekly files for {sat}")

    # Official ILRS/IAG SP3-c satellite ID mapping (#94)
    sp3_id_map = {
        'lageos1': 'L51',
        'lageos2': 'L52',
        'etalon1': 'L53',
        'etalon2': 'L54',
        'lares': 'L60',
        'lares2': 'L67',
    }
    target_sat_id = sp3_id_map.get(sat_lower)

    # Re-check cache after downloading - collect all overlapping files and merge
    overlapping_files = []
    if sat_cache.exists():
        for week_dir in sorted(sat_cache.iterdir()):
            if not week_dir.is_dir():
                continue
            sp3_files = list(week_dir.glob("*.sp3*"))
            if not sp3_files:
                continue
            # Skip merged/pkl files in this pass
            sp3_files = [f for f in sp3_files if not f.name.startswith('merged_')]
            if not sp3_files:
                continue
            ilrs_files = [f for f in sp3_files if 'ilrsa' in f.name.lower() or 'ilrsb' in f.name.lower()]
            other_files = [f for f in sp3_files if f not in ilrs_files]
            candidates = list(reversed(sorted(ilrs_files))) + list(reversed(sorted(other_files)))
            for chosen in candidates:
                try:
                    test_eph = parse_sp3_positions(chosen, sat_id=target_sat_id)
                    if len(test_eph.epochs) == 0:
                        continue
                    file_start = datetime.fromtimestamp(test_eph.epochs[0], tz=timezone.utc)
                    file_end = datetime.fromtimestamp(test_eph.epochs[-1], tz=timezone.utc)
                    if file_end >= start_date and file_start <= end_date:
                        overlapping_files.append((chosen, file_start, file_end))
                        break
                except Exception:
                    continue

    if overlapping_files:
        if len(overlapping_files) == 1:
            chosen = overlapping_files[0][0]
            logger.info(f"SP3 orbit found: {chosen.name} (covers {overlapping_files[0][1].date()} to {overlapping_files[0][2].date()})")
            return chosen
        else:
            logger.info(f"SP3 orbit: merging {len(overlapping_files)} files for {sat} (ID={target_sat_id})")
            for f, s, e in overlapping_files[:5]:
                logger.info(f"  {f.name} (covers {s.date()} to {e.date()})")
            if len(overlapping_files) > 5:
                logger.info(f"  ... and {len(overlapping_files) - 5} more")

            merged_records = []
            for sp3_file, _, _ in sorted(overlapping_files, key=lambda x: x[1]):
                try:
                    eph = parse_sp3_positions(sp3_file, sat_id=target_sat_id)
                    has_v = eph.vel_m_per_s is not None and len(eph.vel_m_per_s) == len(eph.epochs)
                    for idx_e in range(len(eph.epochs)):
                        ve = eph.vel_m_per_s[idx_e].tolist() if has_v else None
                        merged_records.append((float(eph.epochs[idx_e]), eph.pos_m[idx_e].tolist(), ve))
                except Exception as e:
                    logger.debug(f"Skipping {sp3_file.name}: {type(e).__name__}: {e}")
                    continue

            if not merged_records:
                logger.warning(f"No SP3 orbit found for {sat} covering {start_date.date()} to {end_date.date()} (merge failed)")
                return None

            merged_records.sort(key=lambda x: x[0])
            seen_epochs = set()
            unique_records = []
            for epoch_val, pos_val, vel_val in merged_records:
                if epoch_val not in seen_epochs:
                    seen_epochs.add(epoch_val)
                    unique_records.append((epoch_val, pos_val, vel_val))
            merged_epochs = [x[0] for x in unique_records]
            merged_pos = [x[1] for x in unique_records]
            all_have_vel = all(x[2] is not None for x in unique_records)
            merged_vel = np.array([x[2] for x in unique_records], dtype=float) if all_have_vel else None

            merged_eph = SatelliteEphemeris(
                epochs=np.array(merged_epochs, dtype=float),
                pos_m=np.array(merged_pos, dtype=float),
                source='sp3',
                vel_m_per_s=merged_vel,
            )

            merged_path = sat_cache / f"merged_v2_{sat_lower}_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.sp3"
            import pickle
            with open(merged_path.with_suffix('.pkl'), 'wb') as f:
                pickle.dump(merged_eph, f)

            logger.info(f"SP3 merged: {len(merged_epochs)} epochs from {datetime.fromtimestamp(merged_epochs[0], tz=timezone.utc).date()} to {datetime.fromtimestamp(merged_epochs[-1], tz=timezone.utc).date()}")
            return merged_path.with_suffix('.pkl')

    logger.warning(f"No SP3 orbit found for {sat} covering {start_date.date()} to {end_date.date()}")
    return None


def select_cpf_file_for_satellite(session: requests.Session, sat: str, year: int, cache_dir: Path) -> Optional[Path]:
    """
    Find and download the best CPF file for a given satellite and year.
    Prioritizes archive/slr/cpf_predicts_v2/{year}/{sat}/ over current.
    NOTE: CPF files are PREDICTIONS with 100-1000 km errors. Use SP3 for precise analysis.
    """
    base = "https://cddis.nasa.gov/archive/slr/cpf_predicts_v2"

    candidates = [
        f"{base}/{year}/{sat}/",        # Standard archive: 2024/lageos1/
        f"{base}/{year}/{sat.upper()}/", # Capitalized variant
    ]

    for remote_dir in candidates:
        try:
            files = list_remote_files(session, remote_dir)
        except Exception:
            continue

        # Prefer files containing the year; otherwise just take the last file.
        cpf_files = [f for f in files if f.lower().endswith((".cpf", ".cpf.gz", ".txt")) or "cpf" in f.lower()]
        if not cpf_files:
            cpf_files = files

        cpf_files = sorted(set(cpf_files))
        if not cpf_files:
            continue

        chosen = cpf_files[-1]
        url = remote_dir.rstrip("/") + "/" + chosen
        dest = cache_dir / sat / str(year) / chosen
        try:
            return download_file(session, url, dest)
        except Exception:
            continue

    # Fallback to current
    try:
        remote_dir = f"{base}/current/"
        files = list_remote_files(session, remote_dir)
        # Choose a file that contains the satellite name if possible
        sat_lower = sat.lower()
        matches = [f for f in files if sat_lower in f.lower()]
        pool = sorted(matches) if matches else sorted(files)
        if not pool:
            return None
        chosen = pool[-1]
        url = remote_dir.rstrip("/") + "/" + chosen
        dest = cache_dir / "current" / chosen
        return download_file(session, url, dest)
    except Exception:
        return None


def _fetch_sp3_worker(args):
    """Worker function for parallel SP3 fetching."""
    session, sat, start_date, end_date, cache_dir = args
    try:
        path = select_sp3_file_for_satellite(session, sat, start_date, end_date, cache_dir)
        return (sat, path)
    except Exception as e:
        logger.error(f"SP3 worker failed for {sat}: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return (sat, None)


def _fetch_cpf_worker(args):
    """Worker function for parallel CPF fetching."""
    session, sat, year, cache_dir = args
    try:
        path = select_cpf_file_for_satellite(session, sat, year, cache_dir)
        return (sat, year, path)
    except Exception:
        return (sat, year, None)


def atomic_write_json(obj: object, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    tmp.replace(path)


# Satellites with known SP3 precise orbit availability from ILRS
SATELLITES_WITH_SP3 = {'lageos1', 'lageos2', 'lares', 'lares2', 'etalon1', 'etalon2'}


def _vectorized_station_ecef(t_unix: np.ndarray, stations_int: np.ndarray, resource_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Exact vectorized station ECEF position + radial solid-Earth tide matching step_2_1."""
    slrf_candidates = sorted(resource_dir.glob("SLRF2020*POS+VEL*.snx*"))
    if not slrf_candidates:
        raise RuntimeError(f"Missing cached SLRF2020 SINEX in {resource_dir}")
    states = load_slrf2020_station_states(slrf_candidates[-1])
    ecc_path = resource_dir / "ecc_xyz.snx"
    ecc = load_ilrs_eccentricities(ecc_path) if ecc_path.exists() else {}

    out = np.empty((len(t_unix), 3), dtype=np.float64)
    epochs = pd.to_datetime(t_unix, unit="s", utc=True)
    for sta in np.unique(stations_int):
        mask = stations_int == sta
        state = states.get(str(int(sta)))
        if state is None:
            raise RuntimeError(f"Missing SLRF2020 station state: {sta}")
        dt_yr = (t_unix[mask] - state.ref_epoch_utc.timestamp()) / (365.25 * 86400.0)
        xyz = np.array([state.x_m, state.y_m, state.z_m], dtype=np.float64)
        vel = np.array([state.vx_m_per_yr, state.vy_m_per_yr, state.vz_m_per_yr], dtype=np.float64)
        out[mask] = xyz[None, :] + dt_yr[:, None] * vel[None, :]
        entries = ecc.get(str(int(sta)), [])
        if entries:
            assigned = np.zeros(int(mask.sum()), dtype=bool)
            idx = np.flatnonzero(mask)
            ep = epochs[idx]
            for s_dt, e_dt, dxyz in entries:
                active = (ep >= s_dt) & (ep <= e_dt)
                out[idx[active]] += dxyz
                assigned |= active
            if not np.all(assigned):
                out[idx[~assigned]] += entries[-1][2]

    jd = (t_unix - 946728000.0) / 86400.0 + 2451545.0
    T = (jd - 2451545.0) / 36525.0
    rad = np.radians
    L0, M = rad(280.46646 + 36000.76983 * T), rad(357.52911 + 35999.05029 * T)
    C_eq = rad((1.914602 - 0.004817 * T) * np.sin(M) + 0.019993 * np.sin(2.0 * M))
    eps = rad(23.439291 - 0.0130042 * T)
    sr = 1.000001018 * (1.0 - 0.016708634 * np.cos(M)) * 149597870700.0
    sl = L0 + C_eq
    sun = np.column_stack((sr * np.cos(sl), sr * np.sin(sl) * np.cos(eps), sr * np.sin(sl) * np.sin(eps)))

    Lm = rad(218.3165 + 481267.8813 * T)
    Mm = rad(134.9634 + 477198.8675 * T)
    D = rad(297.8502 + 445267.1115 * T)
    F = rad(93.2721 + 483202.0175 * T)
    ml = Lm + rad(6.289 * np.sin(Mm) - 1.274 * np.sin(2.0 * D - Mm) + 0.658 * np.sin(2.0 * D))
    mb = rad(5.128 * np.sin(F))
    mr = (385000.56 - 20905.355 * np.cos(Mm)) * 1000.0
    moon = np.column_stack((
        mr * np.cos(mb) * np.cos(ml),
        mr * np.cos(mb) * np.sin(ml) * np.cos(eps) - mr * np.sin(mb) * np.sin(eps),
        mr * np.cos(mb) * np.sin(ml) * np.sin(eps) + mr * np.sin(mb) * np.cos(eps),
    ))
    era = 2.0 * np.pi * (0.7790572732640 + 1.00273781191135448 * (jd - 2451545.0))
    ce, se = np.cos(era), np.sin(era)

    def _to_ecef(v: np.ndarray) -> np.ndarray:
        return np.column_stack((ce * v[:, 0] + se * v[:, 1], -se * v[:, 0] + ce * v[:, 1], v[:, 2]))

    unit = out / np.linalg.norm(out, axis=1)[:, None]
    displacement = np.zeros_like(out)
    for body, gm in ((_to_ecef(sun), 1.32712440018e20), (_to_ecef(moon), 4.902800066e12)):
        rb = np.linalg.norm(body, axis=1)
        bu = body / rb[:, None]
        cp = np.sum(unit * bu, axis=1)
        factor = (gm / 3.986004418e14) * (6378136.6 / rb) ** 3 * 6378136.6
        dr = factor * 0.6078 * (1.5 * cp**2 - 0.5)
        sp = np.where(np.abs(cp) < 0.9999, np.sqrt(np.maximum(0.0, 1.0 - cp**2)), 0.0)
        transverse = factor * 3.0 * 0.0847 * cp * sp
        td = bu - cp[:, None] * unit
        tn = np.linalg.norm(td, axis=1)
        td = np.divide(td, tn[:, None], out=np.zeros_like(td), where=tn[:, None] > 1e-10)
        displacement += dr[:, None] * unit + transverse[:, None] * td
    tide_radial = np.sum(displacement * unit, axis=1)
    return out + displacement, tide_radial


def offline_recompute_cached_residuals() -> int:
    """Recompute all cached SLR residuals locally using 12-point IERS Lagrange SP3
    interpolation, full 5-satellite ILRS CoM offsets, exact Earth-rotation signs,
    and orography-free NCEP barometric tropospheric pressure anomalies.
    """
    import pickle

    out_csv = OUTPUTS_DIR / "step_2_1_slr_residuals.csv"
    out_json = OUTPUTS_DIR / "step_2_1_slr_residuals_summary.json"
    if not out_csv.exists():
        logger.error(f"Cached CSV not found: {out_csv}")
        return 2

    logger.info(f"Loading cached normal-point table: {out_csv}")
    df = pd.read_csv(out_csv)
    ep = pd.to_datetime(df["epoch_utc"], format="mixed", utc=True)
    t_unix = ep.to_numpy(dtype="datetime64[us]").astype("int64") / 1e6
    years = ep.dt.year.to_numpy()
    stations_int = df["station"].to_numpy(dtype=np.int64)
    sats_arr = df["satellite"].astype(str).str.lower().to_numpy()

    resource_dir = DATA_ROOT / "products" / "resource"
    sp3_root = DATA_ROOT / "products" / "orbits" / "sp3"
    sta_ecef, tide_radial = _vectorized_station_ecef(t_unix, stations_int, resource_dir)

    OMEGA_E = 7.2921151467e-5
    GM_EARTH = 3.986004418e14

    def _rot_z(xyz: np.ndarray, ang: np.ndarray) -> np.ndarray:
        c, s = np.cos(ang), np.sin(ang)
        return np.column_stack((c * xyz[:, 0] - s * xyz[:, 1], s * xyz[:, 0] + c * xyz[:, 1], xyz[:, 2]))

    sp3_id_map = {"lageos1": "L51", "lageos2": "L52", "etalon1": "L53", "etalon2": "L54", "lares": "L60", "lares2": "L67"}

    new_model = df["model_range_m"].to_numpy(dtype=np.float64).copy()
    sat_pos_all = np.full((len(df), 3), np.nan, dtype=np.float64)
    updated_mask = np.zeros(len(df), dtype=bool)

    for sat_name in sorted(np.unique(sats_arr)):
        sat_dir = sp3_root / sat_name
        if not sat_dir.exists():
            continue
        for yr in sorted(np.unique(years[sats_arr == sat_name])):
            idx = np.flatnonzero((sats_arr == sat_name) & (years == yr))
            if len(idx) == 0:
                continue
            pkl_path = sat_dir / f"merged_v2_{sat_name}_{yr}0101_{yr}1231.pkl"
            eph: Optional[SatelliteEphemeris] = None
            if pkl_path.exists():
                with open(pkl_path, "rb") as fh:
                    eph = pickle.load(fh)
            else:
                # Merge weekly SP3s for this year (e.g. 2015) with graceful corrupt-file fallback
                s_dt = datetime(int(yr), 1, 1, tzinfo=timezone.utc)
                e_dt = datetime(int(yr), 12, 31, 23, 59, 59, tzinfo=timezone.utc)
                chosen_path = select_sp3_file_for_satellite(requests.Session(), sat_name, s_dt, e_dt, sp3_root)
                if chosen_path is not None:
                    if chosen_path.suffix == ".pkl":
                        with open(chosen_path, "rb") as fh:
                            eph = pickle.load(fh)
                    else:
                        eph = parse_sp3_positions(chosen_path, sat_id=sp3_id_map.get(sat_name))
            if eph is None:
                logger.warning(f"No cached SP3 ephemeris for {sat_name} {yr} ({len(idx)} rows kept as-is)")
                continue

            up = df["obs_range_m"].to_numpy(dtype=np.float64)[idx] / C_M_S
            dn = up.copy()
            ok = np.ones(len(idx), dtype=bool)
            sat_i = np.zeros((len(idx), 3), dtype=np.float64)
            for _ in range(3):
                sat_i, ok_i = interp_lagrange12_many(eph, t_unix[idx] + up)
                ok &= ok_i
                sat_safe = np.where(np.isfinite(sat_i), sat_i, 0.0)
                tx = _rot_z(sta_ecef[idx], -OMEGA_E * up)
                rx = _rot_z(sta_ecef[idx], +OMEGA_E * dn)
                up = np.linalg.norm(sat_safe - tx, axis=1) / C_M_S
                dn = np.linalg.norm(sat_safe - rx, axis=1) / C_M_S
            tx = _rot_z(sta_ecef[idx], -OMEGA_E * up)
            rx = _rot_z(sta_ecef[idx], +OMEGA_E * dn)
            sat_i, ok_i = interp_lagrange12_many(eph, t_unix[idx] + up)
            ok &= ok_i
            mod_r = 0.5 * (np.linalg.norm(sat_i - tx, axis=1) + np.linalg.norm(sat_i - rx, axis=1))
            good_rows = idx[ok]
            new_model[good_rows] = mod_r[ok]
            sat_pos_all[good_rows] = sat_i[ok]
            updated_mask[good_rows] = True
            logger.info(f"Lagrange-12 recomputed {sat_name} {yr}: {int(ok.sum()):,}/{len(idx):,} valid")

    # Drop any rows where 12-point stencil hit an ephemeris gap so downstream geometry matches 100%
    if not np.all(updated_mask):
        n_before = len(df)
        keep = updated_mask
        df = df.loc[keep].reset_index(drop=True)
        ep = ep.loc[keep].reset_index(drop=True)
        t_unix = t_unix[keep]
        stations_int = stations_int[keep]
        sats_arr = sats_arr[keep]
        sta_ecef = sta_ecef[keep]
        tide_radial = tide_radial[keep]
        new_model = new_model[keep]
        sat_pos_all = sat_pos_all[keep]
        logger.info(f"Retained {len(df):,}/{n_before:,} rows with complete 12-point SP3 stencil")

    # Vectorized station LLA, elevation, standard Mendes-Pavlis/Marini-Murray tropo + NCEP anomaly
    p_xy = np.hypot(sta_ecef[:, 0], sta_ecef[:, 1])
    lon_rad = np.arctan2(sta_ecef[:, 1], sta_ecef[:, 0])
    a_wgs, f_wgs = 6378137.0, 1.0 / 298.257223563
    e2_wgs = 2.0 * f_wgs - f_wgs**2
    lat_rad = np.arctan2(sta_ecef[:, 2], p_xy * (1.0 - e2_wgs))
    for _ in range(5):
        slat = np.sin(lat_rad)
        N_curv = a_wgs / np.sqrt(1.0 - e2_wgs * slat**2)
        h_m = p_xy / np.cos(lat_rad) - N_curv
        lat_rad = np.arctan2(sta_ecef[:, 2], p_xy * (1.0 - e2_wgs * N_curv / (N_curv + h_m)))
    slat, clat = np.sin(lat_rad), np.cos(lat_rad)
    slon, clon = np.sin(lon_rad), np.cos(lon_rad)
    N_curv = a_wgs / np.sqrt(1.0 - e2_wgs * slat**2)
    h_m = p_xy / clat - N_curv

    los = sat_pos_all - sta_ecef
    e_comp = -slon * los[:, 0] + clon * los[:, 1]
    n_comp = -slat * clon * los[:, 0] - slat * slon * los[:, 1] + clat * los[:, 2]
    u_comp = clat * clon * los[:, 0] + clat * slon * los[:, 1] + slat * los[:, 2]
    elev_deg = np.degrees(np.arctan2(u_comp, np.hypot(e_comp, n_comp)))

    elev_clamped = np.maximum(elev_deg, 2.0)
    el_r = np.radians(elev_clamped)
    h_km = h_m / 1000.0
    P_std = 1013.25 * np.exp(-h_km / 8.5)
    f_lat = 1.0 - 0.00266 * np.cos(2.0 * lat_rad) - 0.00028 * h_km
    z_delay = 0.002416579 * P_std / f_lat
    tan_e = np.where(elev_clamped < 89.9, np.tan(el_r), 1e10)
    mapping = 1.0 / (np.sin(el_r) + 0.00143 / (tan_e + 0.0455))
    tropo_1way = z_delay * mapping  # one-way standard delay (m)

    ncep_map = load_ncep_pressure_interpolators()
    ncep_applied = 0
    for sta in np.unique(stations_int):
        entry = ncep_map.get(str(int(sta)))
        if entry is None:
            continue
        m_sta = stations_int == sta
        t_sta = t_unix[m_sta]
        in_rng = (t_sta >= entry[0][0] - 21600.0) & (t_sta <= entry[0][-1] + 21600.0)
        if np.any(in_rng):
            idx_sta = np.flatnonzero(m_sta)[in_rng]
            p_inst = np.interp(t_unix[idx_sta], entry[0], entry[1])
            tropo_1way[idx_sta] *= (p_inst / entry[2])
            ncep_applied += len(idx_sta)
    logger.info(f"Applied orography-free NCEP pressure anomaly to {ncep_applied:,}/{len(df):,} normal points")

    # One-way Shapiro delay and exact CoM offset
    r_sta = np.linalg.norm(sta_ecef, axis=1)
    r_sat = np.linalg.norm(sat_pos_all, axis=1)
    rho_inst = np.linalg.norm(los, axis=1)
    shapiro_1way = (2.0 * GM_EARTH / (C_M_S**2)) * np.log(
        (r_sta + r_sat + rho_inst) / np.maximum(r_sta + r_sat - rho_inst, 1.0)
    )
    com_arr = np.array([LAGEOS_COM_CORRECTION_M.get(s, 0.0) for s in sats_arr], dtype=np.float64)
    sagnac_arr = new_model - rho_inst

    obs_raw = df["obs_range_m"].to_numpy(dtype=np.float64)
    obs_corr = obs_raw - tropo_1way - shapiro_1way + com_arr
    resid_m = obs_corr - new_model

    df["obs_range_corrected_m"] = obs_corr
    df["model_range_m"] = new_model
    df["tropo_delay_m"] = tropo_1way
    df["com_correction_m"] = com_arr
    df["tide_radial_m"] = tide_radial
    df["ocean_radial_m"] = 0.0
    df["shapiro_delay_m"] = shapiro_1way
    df["sagnac_delay_m"] = sagnac_arr
    df["residual_m"] = resid_m
    df["residual_mm"] = resid_m * 1000.0
    df["elevation_deg"] = elev_deg

    df.to_csv(out_csv, index=False)
    df_valid = df[df["residual_mm"].abs() < 500.0]

    total_obs = int(len(df))
    valid_obs = int(len(df_valid))
    outliers = total_obs - valid_obs
    summary = {
        "spec": {
            "start": ep.min().isoformat(),
            "end": ep.max().isoformat(),
            "total_years": int(ep.dt.year.nunique()),
            "min_elevation_deg": 10.0,
            "station_source": "SLRF2020",
            "orbit_source": "SP3 (ILRS/ASI/GFZ) - 12-point IERS Lagrange",
            "troposphere_model": "Mendes-Pavlis / Marini-Murray + NCEP synoptic pressure anomaly",
            "com_offsets_m": LAGEOS_COM_CORRECTION_M,
        },
        "counts": {
            "total_observations": total_obs,
            "valid_observations": valid_obs,
            "outliers_excluded": outliers,
            "outlier_percentage": round(100.0 * outliers / max(total_obs, 1), 2),
            "input_obs": total_obs,
            "output_residuals": total_obs,
            "valid_residuals_5m": valid_obs,
            "stations": int(df["station"].nunique()),
            "satellites": int(df["satellite"].nunique()),
            "ncep_pressure_corrected_obs": int(ncep_applied),
        },
        "residual_mm": {
            "mean": float(df_valid["residual_mm"].mean()),
            "std": float(df_valid["residual_mm"].std(ddof=1)),
            "p05": float(df_valid["residual_mm"].quantile(0.05)),
            "p50": float(df_valid["residual_mm"].quantile(0.50)),
            "p95": float(df_valid["residual_mm"].quantile(0.95)),
        },
        "by_station_rms_mm": (
            df_valid.groupby("station")["residual_mm"]
            .apply(lambda s: float(np.sqrt(np.mean(np.square(s.values)))))
            .sort_values(ascending=False)
            .head(25)
            .to_dict()
        ),
        "by_satellite_rms_mm": (
            df_valid.groupby("satellite")["residual_mm"]
            .apply(lambda s: float(np.sqrt(np.mean(np.square(s.values)))))
            .sort_values(ascending=False)
            .head(25)
            .to_dict()
        ),
    }
    atomic_write_json(summary, out_json)
    logger.success(
        f"Offline Lagrange-12 + ILRS CoM + NCEP recompute complete: "
        f"{valid_obs:,}/{total_obs:,} valid (<500 mm, {100.0*valid_obs/total_obs:.2f}%), "
        f"mean={summary['residual_mm']['mean']:.2f} mm, std={summary['residual_mm']['std']:.2f} mm"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="TEP-SLR Step 2.1: Compute SLR range residuals using SP3 precise orbits and SLRF2020 station coordinates")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2024-01-02")
    parser.add_argument("--max-np2-files", type=int, default=0)
    parser.add_argument("--min-elevation-deg", type=float, default=10.0)
    parser.add_argument("--satellites", default="lageos1,lageos2,etalon1,etalon2,lares",
                        help="Comma-separated list of satellites to process (default: lageos1,lageos2,etalon1,etalon2,lares). Use 'all' to try all satellites with known SP3 availability.")
    parser.add_argument("--offline-recompute", action="store_true",
                        help="Recompute 12-point Lagrange SP3 model ranges, full 5-satellite ILRS CoM offsets, Earth-rotation signs, and NCEP barometric pressure anomalies locally on cached observations and SP3 pickles.")
    args = parser.parse_args()

    if args.offline_recompute:
        return offline_recompute_cached_residuals()

    start = parse_yyyy_mm_dd(args.start)
    end = parse_yyyy_mm_dd(args.end)
    if end < start:
        logger.error("--end must be >= --start")
        return 2

    start_dt = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
    end_dt = datetime(end.year, end.month, end.day, 23, 59, 59, tzinfo=timezone.utc)

    auth = get_auth()
    if not auth:
        logger.error("CDDIS/Earthdata auth not found. Configure ~/.netrc for urs.earthdata.nasa.gov or set CDDIS_USER/CDDIS_PASS.")
        return 2

    session = requests.Session()
    session.auth = auth
    session.headers.update({"User-Agent": "TEP-SLR/step_2_1_slr_residuals"})

    # Check both CRD v2 (2022+) and CRD v1 (pre-2022) directories
    np2_roots = [
        DATA_ROOT / "npt_crd_v2" / "allsat",
        DATA_ROOT / "npt_crd" / "allsat"
    ]
    
    np2_files = []
    for np2_root in np2_roots:
        if np2_root.exists():
            files = collect_np2_files(np2_root, start, end, max_files=args.max_np2_files)
            np2_files.extend(files)
            logger.info(f"Found {len(files)} files in {np2_root}")
    
    logger.info(f"NP2 files selected: {len(np2_files)}")

    if not np2_files:
        logger.error("No NP2 files found for date range")
        return 2

    # Download station SINEX (SLRF2020) - authoritative coords
    resource_dir = DATA_ROOT / "products" / "resource"
    resource_dir.mkdir(parents=True, exist_ok=True)

    resource_url = "https://cddis.nasa.gov/archive/slr/products/resource/"
    try:
        resource_files = list_remote_files(session, resource_url)
    except Exception as e:
        logger.error(f"Failed to list CDDIS resource directory: {type(e).__name__}: {e}")
        return 2

    slrf_name = select_slrf2020_sinex_filename(resource_files)
    if not slrf_name:
        logger.error("Could not find an SLRF2020 SINEX file in CDDIS resource directory.")
        logger.error(f"Checked {len(resource_files)} entries under {resource_url}")
        return 2

    slrf2020_url = resource_url.rstrip("/") + "/" + slrf_name
    slrf2020_local = resource_dir / slrf_name

    try:
        download_file(session, slrf2020_url, slrf2020_local)
    except Exception as e:
        logger.error(f"Failed to download SLRF2020 SINEX: {type(e).__name__}: {e}")
        logger.error(f"URL attempted: {slrf2020_url}")
        return 2

    stations = load_slrf2020_station_states(slrf2020_local)
    logger.info(f"Stations loaded from SLRF2020: {len(stations)}")

    # Download ILRS station eccentricities (monument -> telescope SRP, XYZ)
    ecc_url = "https://cddis.nasa.gov/archive/slr/slrecc/ecc_xyz.snx"
    ecc_local = resource_dir / "ecc_xyz.snx"
    try:
        download_file(session, ecc_url, ecc_local)
        station_eccs = load_ilrs_eccentricities(ecc_local)
        logger.info(f"Station eccentricities loaded from ecc_xyz.snx: {len(station_eccs)} stations")
    except Exception as e:
        logger.warning(f"Failed to download ILRS ecc_xyz.snx: {type(e).__name__}: {e}")
        station_eccs = {}

    # Download ILRS Data Handling File for station code mapping
    ilrs_dhf_name = "ILRS_Data_Handling_File_20250513.snx.gz"
    ilrs_dhf_url = resource_url.rstrip("/") + "/" + ilrs_dhf_name
    ilrs_dhf_local = resource_dir / ilrs_dhf_name
    
    try:
        download_file(session, ilrs_dhf_url, ilrs_dhf_local)
    except Exception as e:
        logger.warning(f"Failed to download ILRS DHF, will use SLRF2020 for mapping: {type(e).__name__}: {e}")
        ilrs_dhf_local = slrf2020_local
    
    # Build station code mapping (CRD alphanumeric -> SINEX numeric CDP codes)
    station_code_map = build_station_code_mapping(ilrs_dhf_local)
    logger.info(f"Station code mapping built: {len(station_code_map)} entries")

    # Parse CRD obs
    obs: List[CRDObs] = []
    for fp in np2_files:
        obs.extend(list(iter_crd_observations(fp)))

    if not obs:
        logger.error("No CRD '11' normal-point observations parsed")
        return 2

    df_obs = pd.DataFrame(
        [
            {
                "epoch_utc": o.epoch_utc,
                "station": o.station,
                "satellite": normalize_satellite_name(o.satellite),
                "obs_range_m": o.obs_range_m,
                "tof_s": o.tof_s,
                "elev_reported_deg": o.elev_deg_reported,
                "np2_file": o.file_name,
            }
            for o in obs
        ]
    )

    # Safety clamp: enforce the requested [start, end] window and deduplicate
    # overlapping CRD v1/v2 records on (epoch_utc, station, satellite).
    df_obs = df_obs[(df_obs["epoch_utc"] >= start_dt) & (df_obs["epoch_utc"] <= end_dt)].copy()
    before_dedup = len(df_obs)
    df_obs = df_obs.drop_duplicates(subset=["epoch_utc", "station", "satellite"], keep="first").copy()
    if len(df_obs) < before_dedup:
        logger.info(f"Deduplicated CRD observations: {before_dedup} -> {len(df_obs)} unique records")
    if df_obs.empty:
        logger.error("No observations remain after clamping to requested [start, end] window")
        return 2

    # Apply satellite filter (default: lageos1,lageos2)
    if args.satellites.lower() != 'all':
        requested_sats = [s.strip().lower() for s in args.satellites.split(",")]
        initial_count = len(df_obs)
        df_obs = df_obs[df_obs["satellite"].str.lower().isin(requested_sats)]
        logger.info(f"Satellite filter applied: {requested_sats} -> {len(df_obs)}/{initial_count} observations retained")
        
        if df_obs.empty:
            logger.error(f"No observations found for requested satellites: {requested_sats}")
            return 2
    else:
        # When 'all' is specified, filter to only satellites with known SP3 availability
        initial_count = len(df_obs)
        df_obs = df_obs[df_obs["satellite"].str.lower().isin(SATELLITES_WITH_SP3)]
        logger.info(f"Processing all satellites with SP3: {sorted(SATELLITES_WITH_SP3)} -> {len(df_obs)}/{initial_count} observations retained")

    # Determine satellites needed
    sats = sorted(df_obs["satellite"].unique().tolist())
    
    # Determine observation date range for orbit fetching
    # Use the requested window (not min/max of parsed epochs) to avoid spurious out-of-range dates.
    obs_start = start_dt
    obs_end = end_dt

    sp3_cache = DATA_ROOT / "products" / "orbits" / "sp3"
    sp3_cache.mkdir(parents=True, exist_ok=True)

    # Load SP3 precise ephemerides per satellite
    eph_map: Dict[str, SatelliteEphemeris] = {}
    missing_sp3: List[str] = []

    # Parallelize SP3 fetching (listing + downloading)
    sp3_tasks = []
    for sat in sats:
        sp3_tasks.append((session, sat, obs_start, obs_end, sp3_cache))

    logger.info(f"Fetching SP3 precise orbit files for {len(sp3_tasks)} satellites in parallel...")
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(_fetch_sp3_worker, task) for task in sp3_tasks]
        
        for future in as_completed(futures):
            sat, sp3_path = future.result()
            
            if sp3_path is None:
                missing_sp3.append(sat)
                logger.warning(f"SP3 orbit not found for {sat}")
                continue
                
            try:
                # Official ILRS/IAG SP3-c satellite IDs (#94)
                sp3_id_map = {
                    'lageos1': 'L51',
                    'lageos2': 'L52',
                    'etalon1': 'L53',
                    'etalon2': 'L54',
                    'lares': 'L60',
                    'lares2': 'L67',
                }
                sp3_id = sp3_id_map.get(sat.lower())
                
                # Check if this is a merged pickle file
                if sp3_path.suffix == '.pkl':
                    import pickle
                    with open(sp3_path, 'rb') as f:
                        eph_map[sat] = pickle.load(f)
                    logger.info(f"SP3 loaded (merged): {sat} (ID={sp3_id}) -> {sp3_path.name}")
                else:
                    eph_map[sat] = parse_sp3_positions(sp3_path, sat_id=sp3_id)
                    logger.info(f"SP3 loaded: {sat} (ID={sp3_id}) -> {sp3_path.name}")
            except Exception as e:
                logger.warning(f"SP3 parse failed for {sat} ({sp3_path}): {type(e).__name__}: {e}")

    if not eph_map:
        logger.error("No SP3 precise orbits could be loaded. Step 2.1 cannot proceed.")
        return 2

    rows: List[Dict[str, object]] = []
    missing_station = 0
    missing_ephem = 0
    dropped_low_elev = 0
    unmapped_stations = set()

    for r in df_obs.itertuples(index=False):
        epoch: datetime = r.epoch_utc
        sat = str(r.satellite)
        sta_crd = str(r.station)  # CRD alphanumeric code
        
        # Translate CRD station code to SINEX numeric CDP code
        sta_sinex = station_code_map.get(sta_crd.lower())
        if sta_sinex is None:
            # Try direct lookup (in case it's already numeric)
            sta_sinex = sta_crd
        
        st_state = stations.get(sta_sinex)
        if st_state is None:
            missing_station += 1
            unmapped_stations.add(sta_crd)
            continue

        eph = eph_map.get(sat)
        if eph is None:
            missing_ephem += 1
            continue

        sta_ecef_nominal = propagate_station(st_state, epoch) + lookup_station_eccentricity(station_eccs, sta_sinex, epoch)
        
        # Apply solid Earth tide displacement to station position
        tide_displacement = compute_solid_earth_tide_displacement(sta_ecef_nominal, epoch)
        
        # Apply ocean loading displacement
        ocean_displacement = compute_ocean_loading_displacement(sta_ecef_nominal, epoch)
        
        # Total station displacement
        sta_ecef = sta_ecef_nominal + tide_displacement + ocean_displacement
        tide_radial_m = float(np.dot(tide_displacement, sta_ecef_nominal / np.linalg.norm(sta_ecef_nominal)))
        ocean_radial_m = float(np.dot(ocean_displacement, sta_ecef_nominal / np.linalg.norm(sta_ecef_nominal)))
        
        # Two-way light-time iteration in the bounce-time ECEF frame (#93).
        # CRD epoch_event=2 means epoch is TRANSMIT time t_tx.
        # Since r_GCRS(t) = R_z(+omega_e t) r_ECEF, transforming into ECEF(t_b) gives
        # r_in_ECEF(t_b) = R_z(omega_e * (t - t_b)) r_ECEF(t):
        #   - at transmit t_tx = t_b - tau_up:   R_z(-omega_e * tau_up) * sta_ecef
        #   - at receive  t_rx = t_b + tau_down: R_z(+omega_e * tau_down) * sta_ecef
        OMEGA_E = 7.2921151467e-5
        obs_range_m = float(r.obs_range_m)
        tau_up = obs_range_m / C_M_S
        tau_down = tau_up
        sat_ecef = None
        model_range_m = 0.0

        for _ in range(3):
            bounce_time = epoch.timestamp() + tau_up
            sat_ecef = interp_sat_pos(eph, bounce_time)
            if sat_ecef is None:
                break
            ang_up = -OMEGA_E * tau_up
            c_up, s_up = math.cos(ang_up), math.sin(ang_up)
            sta_tx_in_tb = np.array([
                c_up * sta_ecef[0] - s_up * sta_ecef[1],
                s_up * sta_ecef[0] + c_up * sta_ecef[1],
                sta_ecef[2],
            ], dtype=float)
            d_up = float(np.linalg.norm(sat_ecef - sta_tx_in_tb))
            tau_up = d_up / C_M_S

            ang_dn = +OMEGA_E * tau_down
            c_dn, s_dn = math.cos(ang_dn), math.sin(ang_dn)
            sta_rx_in_tb = np.array([
                c_dn * sta_ecef[0] - s_dn * sta_ecef[1],
                s_dn * sta_ecef[0] + c_dn * sta_ecef[1],
                sta_ecef[2],
            ], dtype=float)
            d_down = float(np.linalg.norm(sat_ecef - sta_rx_in_tb))
            tau_down = d_down / C_M_S
            model_range_m = 0.5 * (d_up + d_down)

        if sat_ecef is None:
            missing_ephem += 1
            continue

        elev_deg = compute_elevation_deg(sta_ecef, sat_ecef)
        if elev_deg < float(args.min_elevation_deg):
            dropped_low_elev += 1
            continue

        # Get station geodetic coordinates for tropospheric correction
        sta_lat, sta_lon, sta_h = ecef_to_lla(float(sta_ecef[0]), float(sta_ecef[1]), float(sta_ecef[2]))

        # Compute tropospheric delay (two-way returned, need one-way), scaled by NCEP pressure anomaly if available
        tropo_delay_2way_m = compute_tropospheric_delay_m(elev_deg, sta_lat, sta_h)
        tropo_delay_1way_m = tropo_delay_2way_m / 2.0
        if 'ncep_map' not in locals():
            ncep_map = load_ncep_pressure_interpolators()
        ncep_entry = ncep_map.get(str(sta_sinex))
        if ncep_entry is not None:
            t_ep = epoch.timestamp()
            if ncep_entry[0][0] - 21600.0 <= t_ep <= ncep_entry[0][-1] + 21600.0:
                p_inst = float(np.interp(t_ep, ncep_entry[0], ncep_entry[1]))
                tropo_delay_1way_m *= (p_inst / ncep_entry[2])

        # Get center-of-mass correction for this satellite
        com_correction_m = LAGEOS_COM_CORRECTION_M.get(sat.lower(), 0.0)

        # Compute Shapiro relativistic delay (one-way)
        shapiro_delay_1way_m = compute_shapiro_delay_m(sta_ecef, sat_ecef)

        # Two-way Earth rotation (Sagnac) is already included exactly in model_range_m
        # via the uplink/downlink station rotation R_z(+-omega_e * tau). Record the
        # residual two-way rotating-frame correction relative to instantaneous separation
        # for diagnostic transparency (#93).
        inst_range_m = float(np.linalg.norm(sat_ecef - sta_ecef))
        sagnac_delay_m = model_range_m - inst_range_m

        # Corrected observed range: subtract tropo delay, subtract Shapiro, add CoM offset.
        # Do NOT subtract the one-way GNSS Sagnac formula from a two-way SLR observable (#93).
        obs_range_corrected_m = float(r.obs_range_m) - tropo_delay_1way_m - shapiro_delay_1way_m + com_correction_m

        # Residual with corrections applied
        resid_m = obs_range_corrected_m - model_range_m

        rows.append(
            {
                "epoch_utc": epoch.isoformat().replace("+00:00", "Z"),
                "station": sta_sinex,
                "satellite": sat,
                "obs_range_m": float(r.obs_range_m),
                "obs_range_corrected_m": obs_range_corrected_m,
                "model_range_m": model_range_m,
                "tropo_delay_m": tropo_delay_1way_m,
                "com_correction_m": com_correction_m,
                "tide_radial_m": tide_radial_m,
                "ocean_radial_m": ocean_radial_m,
                "shapiro_delay_m": shapiro_delay_1way_m,
                "sagnac_delay_m": sagnac_delay_m,
                "residual_m": resid_m,
                "residual_mm": resid_m * 1000.0,
                "elevation_deg": elev_deg,
                "elev_reported_deg": r.elev_reported_deg,
                "np2_file": r.np2_file,
            }
        )

    df = pd.DataFrame(rows)

    out_csv = OUTPUTS_DIR / "step_2_1_slr_residuals.csv"
    out_json = OUTPUTS_DIR / "step_2_1_slr_residuals_summary.json"

    if df.empty:
        logger.error("No residuals computed (empty dataset after matching station+SP3 and elevation filtering).")
        logger.error(f"Missing station coords for {missing_station} obs; missing ephemeris for {missing_ephem} obs; dropped low elev {dropped_low_elev} obs")
        if unmapped_stations:
            logger.error(f"Unmapped CRD station codes: {sorted(unmapped_stations)}")
        return 2

    df.to_csv(out_csv, index=False)

    # Filter for valid residuals for statistics (outlier rejection 0.5m = 500mm)
    # This avoids skewing mean/std with gross errors
    df_valid = df[df["residual_mm"].abs() < 500.0]
    
    if df_valid.empty:
        logger.warning("No residuals remaining after 0.5m outlier rejection!")
        df_valid = df # Fallback

    summary = {
        "spec": {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "min_elevation_deg": float(args.min_elevation_deg),
            "station_source": str(slrf2020_local),
            "orbit_source": "https://cddis.nasa.gov/archive/slr/products/orbits/ (SP3 precise)",
        },
        "counts": {
            "input_np2_files": len(np2_files),
            "input_obs": int(df_obs.shape[0]),
            "output_residuals": int(df.shape[0]),
            "valid_residuals_5m": int(df_valid.shape[0]),
            "stations": int(df["station"].nunique()),
            "satellites": int(df["satellite"].nunique()),
            "missing_station": int(missing_station),
            "missing_ephemeris": int(missing_ephem),
            "dropped_low_elev": int(dropped_low_elev),
            "missing_sp3_satellites": missing_sp3,
        },
        "residual_mm": {
            "mean": float(df_valid["residual_mm"].mean()),
            "std": float(df_valid["residual_mm"].std(ddof=1)) if df_valid.shape[0] > 1 else 0.0,
            "p05": float(df_valid["residual_mm"].quantile(0.05)),
            "p50": float(df_valid["residual_mm"].quantile(0.50)),
            "p95": float(df_valid["residual_mm"].quantile(0.95)),
        },
        "by_station_rms_mm": (
            df_valid.groupby("station")["residual_mm"].apply(lambda s: float(np.sqrt(np.mean(np.square(s.values))))).sort_values(ascending=False).head(25).to_dict()
        ),
        "by_satellite_rms_mm": (
            df_valid.groupby("satellite")["residual_mm"].apply(lambda s: float(np.sqrt(np.mean(np.square(s.values))))).sort_values(ascending=False).head(25).to_dict()
        ),
    }

    atomic_write_json(summary, out_json)

    try:
        apply_paper_style()
        plt.figure(figsize=(8, 4))
        plt.hist(df["residual_mm"].values, bins=120, color="#4A90C2", alpha=0.75)
        plt.xlabel("Residual (mm) = observed range − SP3 modeled geometric range")
        plt.ylabel("Count")
        plt.title("SLR residual distribution")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "step_2_1_slr_residual_hist.png", dpi=300)
        plt.close()

        plt.figure(figsize=(8, 4))
        plt.scatter(df["elevation_deg"].values, df["residual_mm"].values, s=2, alpha=0.25, color="#2D0140")
        plt.xlabel("Elevation (deg)")
        plt.ylabel("Residual (mm)")
        plt.title("SLR residual vs elevation")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "step_2_1_slr_residual_vs_elevation.png", dpi=300)
        plt.close()
    except Exception as e:
        logger.warning(f"Plotting failed: {type(e).__name__}: {e}")

    logger.success(f"Step 2.1 complete. Wrote: {out_csv} and {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
