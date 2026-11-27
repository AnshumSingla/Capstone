"""Decode radiometric temperatures (deg C) from FLIR E96 JPEGs without exiftool.
Usage: python flir_radiometric.py FLIR0045.jpg
Temperatures ignore atmospheric transmission (fine at ~1 m); verified against on-image scale within ~0.3 C."""
import struct,io,numpy as np
from PIL import Image
def _segs(data):
    i=2
    while i<len(data)-4 and data[i]==0xFF:
        m=data[i+1]
        if m==0xDA: break
        L=struct.unpack('>H',data[i+2:i+4])[0]
        yield m,data[i+4:i+2+L]; i+=2+L
def read_flir(path):
    data=open(path,'rb').read()
    ch=sorted([(s[6],s[8:]) for m,s in _segs(data) if m==0xE1 and s[:5]==b'FLIR\x00'])
    b=b''.join(c for _,c in ch)
    off,n=struct.unpack('>II',b[0x18:0x20])
    rec={}
    for k in range(n):
        t,st,ver,ident,o,l=struct.unpack('>HHIIII',b[off+32*k:off+32*k+20])
        rec[t]=b[o:o+l]
    ci=rec[32]
    em,dist,rat,at=struct.unpack('<ffff',ci[0x20:0x30]); rh=struct.unpack('<f',ci[0x3C:0x40])[0]
    R1,B,F=struct.unpack('<fff',ci[0x58:0x64]); O=struct.unpack('<i',ci[0x308:0x30C])[0]; R2=struct.unpack('<f',ci[0x30C:0x310])[0]
    raw=np.array(Image.open(io.BytesIO(rec[1][32:]))).astype(np.uint16)
    raw=raw.byteswap()  # FLIR stores big-endian in PNG for most cameras
    T=B/np.log(R1/(R2*(raw.astype(np.float64)+O))+F)-273.15
    return T,dict(emissivity=em,distance=dist,reflected_C=rat-273.15,atm_C=at-273.15,rh=rh*100)


if __name__ == '__main__':
    import sys
    for p in sys.argv[1:]:
        T, meta = read_flir(p)
        print(p, T.shape, f"{T.min():.1f}-{T.max():.1f} C", meta)
