"""Download the raw Text2KGBench dbpedia-webnlg split.

Purpose:
    Fetch the Text2KGBench dataset archive and extract the `dbpedia_webnlg`
    subset used by the TRACE-KG Text2KGBench experiment.

Inputs:
    - Remote archive: https://github.com/cenguix/Text2KGBench (main branch zip).

Outputs:
    - Extracted dataset files written under TARGET_DIR
      (Experiments/MYNE/Ex4_T2KGBench/dbpedia-webnlg/Raw).

External tools / datasets:
    - requests (HTTP download).
    - Text2KGBench repository (github.com/cenguix/Text2KGBench), dbpedia_webnlg data.
"""
#region:#?   Download Raw Data from Text2KGBench repository 


import os
import zipfile
import requests
import io

URL = "https://github.com/cenguix/Text2KGBench/archive/refs/heads/main.zip"
TARGET_DIR = "Experiments/MYNE/Ex4_T2KGBench/dbpedia-webnlg/Raw"
SUBDIR = "Text2KGBench-main/data/dbpedia_webnlg/"

os.makedirs(TARGET_DIR, exist_ok=True)

r = requests.get(URL)
r.raise_for_status()

with zipfile.ZipFile(io.BytesIO(r.content)) as z:
    for member in z.namelist():
        if member.startswith(SUBDIR) and not member.endswith("/"):
            rel_path = member[len(SUBDIR):]
            out_path = os.path.join(TARGET_DIR, rel_path)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with z.open(member) as src, open(out_path, "wb") as dst:
                dst.write(src.read())

print("Downloaded dbpedia_webnlg to:", TARGET_DIR)




#endregion#? Download Raw Data from Text2KGBench repository
