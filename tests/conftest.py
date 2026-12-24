from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Testes nunca devem herdar o DATABASE_URL real do .env (nem tocar no banco de nuvem).
os.environ["DATABASE_URL"] = "sqlite://"
os.environ["EMBEDDING_ENCRYPTION_KEY"] = "5k-IcxuBpsfCTx_csXsV1MmlSvg7PoyafMz_n7RR-bU="
