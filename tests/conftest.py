import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)                 # model files are loaded by relative path
os.environ.setdefault('MPLBACKEND', 'Agg')
