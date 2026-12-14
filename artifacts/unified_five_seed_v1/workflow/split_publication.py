from pathlib import Path
import hashlib,json,shutil
root=Path(__file__).resolve().parent;dest=root/'publication';archive=dest/'complete_training_records.tar.gz'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
size=archive.stat().st_size;digest=sha(archive);parts=[]
with archive.open('rb') as src:
 for i in range(1,100):
  data=src.read(32*1024*1024)
  if not data:break
  part=dest/f'complete_training_records.tar.gz.part{i:02d}';part.write_bytes(data)
  parts.append(dict(file=part.name,bytes=len(data),sha256=sha(part)))
h=hashlib.sha256()
for part in parts:h.update((dest/part['file']).read_bytes())
assert h.hexdigest()==digest
(dest/'archive.json').write_text(json.dumps(dict(archive=archive.name,bytes=size,sha256=digest,parts=parts),indent=2))
p=dest/'README.md';s=p.read_text().replace('[complete_training_records.tar.gz](complete_training_records.tar.gz)','三个32 MiB以内的分片（见[archive.json](archive.json)）')
fence=chr(96)*3
s+='\n归档按文件名顺序合并后解压。合并文件的SHA-256见archive.json。\n\n'+fence+'sh\ncat complete_training_records.tar.gz.part01 complete_training_records.tar.gz.part02 complete_training_records.tar.gz.part03 > complete_training_records.tar.gz\ntar -xzf complete_training_records.tar.gz\n'+fence+'\n'
p.write_text(s)
archive.unlink()
shutil.copy2(Path(__file__),dest/'workflow/split_publication.py')
(dest/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(dest).as_posix()}\n' for p in sorted(dest.rglob('*')) if p.is_file() and p.name!='SHA256SUMS'))
print(json.dumps(dict(original_files=8218,archive_bytes=size,parts=parts)))
