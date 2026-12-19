"""Minimal pure Python reader for simple parquet v1 SNAPPY dictionary/plain byte-array and int32 columns.
For offline data recovery, not a general parquet implementation."""
import ctypes,struct,os
from thrift.protocol.TCompactProtocol import TCompactProtocol
from thrift.transport.TTransport import TMemoryBuffer,TFileObjectTransport
from thrift.Thrift import TType

def read(p,t):
 if t==TType.STRUCT:
  d={};p.readStructBegin()
  while 1:
   _,typ,f=p.readFieldBegin()
   if typ==TType.STOP: break
   d[f]=read(p,typ);p.readFieldEnd()
  p.readStructEnd();return d
 if t in (TType.LIST,TType.SET):
  typ,n=p.readListBegin();v=[read(p,typ) for _ in range(n)];p.readListEnd();return v
 if t==TType.MAP:
  kt,vt,n=p.readMapBegin();v={read(p,kt):read(p,vt) for _ in range(n)};p.readMapEnd();return v
 if t==TType.STRING:return p.readBinary()
 if t in (TType.I64,TType.I32,TType.I16,TType.BYTE,TType.DOUBLE,TType.BOOL):
  return {TType.I64:p.readI64,TType.I32:p.readI32,TType.I16:p.readI16,TType.BYTE:p.readByte,TType.DOUBLE:p.readDouble,TType.BOOL:p.readBool}[t]()
 raise ValueError(t)

def parse(b):return read(TCompactProtocol(TMemoryBuffer(b)),TType.STRUCT)
_lib=ctypes.CDLL('libsnappy.so.1')
_lib.snappy_uncompress.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t)]
_lib.snappy_uncompress.restype=ctypes.c_int

def unsnap(data,n):
 src=ctypes.create_string_buffer(data,len(data));dst=ctypes.create_string_buffer(n);sz=ctypes.c_size_t(n)
 ret=_lib.snappy_uncompress(src,len(data),dst,ctypes.byref(sz))
 if ret:raise ValueError(f'snappy error {ret}, {len(data)} {n}')
 return dst.raw[:sz.value]

def read_varint(b,pos):
 x=0;k=0
 while True:
  c=b[pos];pos+=1;x|=(c&127)<<k
  if c<128:return x,pos
  k+=7

def rle_hybrid(b,bitwidth,num):
 out=[];pos=0;mask=(1<<bitwidth)-1
 while len(out)<num:
  hdr,pos=read_varint(b,pos)
  if hdr&1:
   groups=hdr>>1;num_bytes=groups*bitwidth
   block=b[pos:pos+num_bytes];pos+=num_bytes
   acc=int.from_bytes(block,'little')
   out.extend((acc>>(i*bitwidth))&mask for i in range(groups*8))
  else:
   run=hdr>>1;n=(bitwidth+7)//8
   val=int.from_bytes(b[pos:pos+n],'little');pos+=n
   out.extend([val]*run)
 return out[:num]

def read_plain(b,n,typ):
 out=[];p=0
 for i in range(n):
  if typ==6:
   ln=struct.unpack_from('<I',b,p)[0];p+=4
   out.append(b[p:p+ln].decode('utf-8'));p+=ln
  elif typ==1:
   out.append(struct.unpack_from('<i',b,p)[0]);p+=4
  elif typ==2:
   out.append(struct.unpack_from('<q',b,p)[0]);p+=8
  else: raise ValueError('type '+str(typ))
 return out

def read_parquet(path,columns=None):
 with open(path,'rb') as f:
  f.seek(-8,2);z=f.read(8); assert z[-4:]==b'PAR1'
  msize=struct.unpack('<I',z[:4])[0];f.seek(-8-msize,2);meta=parse(f.read(msize))
  names=[x[4].decode() for x in meta[2][1:]]
  if columns is None:columns=names
  output={name:[] for name in columns}
  for rg_idx,rg in enumerate(meta[4]):
   for col in rg[1]:
    md=col[3];name=md[3][0].decode()
    if name not in output:continue
    num_values=md[5];typ=md[1]
    off=md.get(11,md[9]);f.seek(off)
    dictionary=None;values=[]
    while len(values)<num_values:
     proto=TCompactProtocol(TFileObjectTransport(f))
     hdr=read(proto,TType.STRUCT)
     data=f.read(hdr[3]);assert len(data)==hdr[3]
     raw=unsnap(data,hdr[2]) if md[4]==1 else data
     page_kind=hdr[1]
     if page_kind==2:
      dh=hdr[7];dictionary=read_plain(raw,dh[1],typ)
     elif page_kind==0:
      dh=hdr[5];n=dh[1];ptr=0
      # Max repetition = 0; max definition = 1, if optional.
      ll=struct.unpack_from('<I',raw,ptr)[0];ptr+=4
      valid=rle_hybrid(raw[ptr:ptr+ll],1,n);ptr+=ll
      n_valid=sum(bool(x) for x in valid)
      enc=dh[2]
      if enc in (8,2):
       bw=raw[ptr];ptr+=1
       ids=rle_hybrid(raw[ptr:],bw,n_valid)
       found=[dictionary[idx] for idx in ids]
      elif enc==0:found=read_plain(raw[ptr:],n_valid,typ)
      else:raise NotImplementedError(f'encoding {enc} {name}')
      it=iter(found)
      values.extend([next(it) if d else None for d in valid])
     else:raise NotImplementedError(f'page kind {page_kind}')
    output[name].extend(values[:num_values])
  return output

if __name__=='__main__':
 import sys
 for fn in sys.argv[1:]:
  data=read_parquet(fn)
  print(fn,{k:len(v) for k,v in data.items()})
  for i in range(2):print({k:str(v[i])[:180] for k,v in data.items()})
