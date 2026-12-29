"""Read KiwiSDR IQ .wav files straight from the zip (never extracted)."""
import zipfile, struct, numpy as np
ZIP='DATA/work/radio/raw/kiwiclient.zip'
def names():
    z=zipfile.ZipFile(ZIP); return sorted(i.filename for i in z.infolist() if i.filename.endswith('.wav') and i.file_size>1e6)
def read(name):
    b=zipfile.ZipFile(ZIP).read(name)
    assert b[:4]==b'RIFF' and b[8:12]==b'WAVE'
    p=12; fmt=None; parts=[]; gps=[]; n=0; chunks={}
    while p+8<=len(b):
        cid=b[p:p+4]; sz=struct.unpack('<I',b[p+4:p+8])[0]; q=p+8
        chunks[cid]=chunks.get(cid,0)+1
        if cid==b'fmt ': fmt=struct.unpack('<HHIIHH',b[q:q+16])
        elif cid==b'kiwi':
            last,_,sec,nsec=struct.unpack('<BBII',b[q:q+10]); gps.append((n,last,sec,nsec))
        elif cid==b'data':
            sz=min(sz,len(b)-q); a=np.frombuffer(b,'<i2',count=sz//2,offset=q); parts.append(a); n+=len(a)//2
        p=q+sz+(sz&1)
    a=np.concatenate(parts).reshape(-1,2)
    return fmt,a,np.array(gps,dtype=np.int64),chunks
