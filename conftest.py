"""
Configuración raíz de pytest.

Agrega la raíz del proyecto al sys.path para que los tests
puedan importar desde src/ directamente.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
