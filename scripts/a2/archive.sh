# Package only completed stages, resolving frozen input links.
set -eo pipefail
cd "$Z"
mkdir -p delivery delivery-checks
stem="MZ2603-A2-P2-$1"
kind=$2
shift 2
if [[ $kind == zip ]]; then
  file="delivery/$stem.zip"
  python - "$file" "$@" <<'PY'
import sys,zipfile
from pathlib import Path
with zipfile.ZipFile(sys.argv[1],"x",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
 for x in sys.argv[2:]:
  p=Path(x)
  for r in sorted(p.rglob('*')) if p.is_dir() else [p]:
   if r.is_file():z.write(r)
with zipfile.ZipFile(sys.argv[1]) as z:
 assert z.testzip() is None
 print("zip OK",len(z.namelist()))
PY
else
  file="delivery/$stem.tar.zst"
  tar --dereference -cf - "$@" | zstd -q -T5 -3 -o "$file"
  zstd -tq "$file"
  zstd -dc "$file" | tar -tf - > "delivery-checks/$stem.files"
fi
(cd delivery;sha256sum "${file##*/}" > "../delivery-checks/$stem.sha256")
du -h "$file"
