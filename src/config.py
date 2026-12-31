"""Configuration centrale du projet IoT-Edge Defender."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"

SEED = 42

# Sujet : "4 catégories au maximum". L'ordre définit l'indice de classe.
# Catégories possibles : Benign, DDoS, DoS, Mirai, Recon, Spoofing, BruteForce, Web
CATEGORIES = ["Benign", "DDoS", "Mirai", "Recon"]
BENIGN = "Benign"

META_COLS = ["category", "label_raw", "source_file"]  # colonnes non utilisées comme features

# 46 features de CICIoT2023 (utilisées seulement par le générateur synthétique / les tests).
FEATURE_NAMES = [
    "flow_duration", "Header_Length", "Protocol Type", "Duration", "Rate", "Srate", "Drate",
    "fin_flag_number", "syn_flag_number", "rst_flag_number", "psh_flag_number",
    "ack_flag_number", "ece_flag_number", "cwr_flag_number", "ack_count", "syn_count",
    "fin_count", "urg_count", "rst_count", "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH",
    "IRC", "TCP", "UDP", "DHCP", "ARP", "ICMP", "IGMP", "IPv", "LLC", "Tot sum", "Min", "Max",
    "AVG", "Std", "Tot size", "IAT", "Number", "Magnitue", "Radius", "Covariance", "Variance",
    "Weight",
]


def to_category(label: str) -> str:
    l = str(label).strip().lower().replace(" ", "")
    if l in ("benigntraffic", "benign"):
        return "Benign"
    if l.startswith("ddos"):
        return "DDoS"
    if l.startswith("dos"):
        return "DoS"
    if l.startswith("mirai"):
        return "Mirai"
    if l.startswith("recon") or l == "vulnerabilityscan":
        return "Recon"
    if l in {"mitm-arpspoofing", "dns_spoofing"}:
        return "Spoofing"
    if l == "dictionarybruteforce":
        return "BruteForce"
    return "Web"