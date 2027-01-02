import hashlib
import pathlib
import shutil
import time
import urllib.request

rev = "afaac338583a34e7437504a26f2bfb12f7424285"
dst = pathlib.Path("datos/train-00000-of-00004.parquet")
dst.parent.mkdir(exist_ok=True)
for attempt in range(3):
    try:
        with (
            urllib.request.urlopen(
                f"https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/resolve/{rev}/data/{dst.name}",
                timeout=60,
            ) as response,
            dst.open("wb") as f,
        ):
            shutil.copyfileobj(response, f, length=1024**2)
        assert (
            hashlib.file_digest(dst.open("rb"), "sha256").hexdigest()
            == "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766"
        )
        break
    except Exception:
        if attempt == 2:
            raise
        time.sleep(2**attempt)
print("DATA OK", dst.stat().st_size, flush=True)
