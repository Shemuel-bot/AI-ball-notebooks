"""Minimal offline parquet v1/v2 BYTE_ARRAY string-column reader using Apache Thrift.
Specific to flat nonnested strings in uploaded MATH parquet. No external parquet packages.
"""
import io,os,struct,ctypes,json
from thrift.protocol import TCompactProtocol
from thrift.transport import TTransport
from thrift.Thrift import TType

def read_value(p,typ):
    if typ==TType.BOOL:return p.readBool()
    if typ==TType.BYTE:return p.readByte()
    if typ==TType.I16:return p.readI16()
    if typ==TType.I32:return p.readI32()
    if typ==TType.I64:return p.readI64()
    if typ==TType.DOUBLE:return p.readDouble()
    if typ==TType.STRING:return p.readBinary().decode('utf-8','replace')
    if typ==TType.STRUCT: return read_struct(p)
    if typ in (TType.LIST,TType.SET):
        et,n=p.readListBegin()
        vals=[read_value(p,et) for _ in range(n)]
        p.readListEnd()
        return vals
    if typ==TType.MAP:
        kt,vt,n=p.readMapBegin(); vals={read_value(p,kt):read_value(p,vt) for _ in range(n)};p.readMapEnd();return vals
    raise ValueError(f'type {typ} unknown')

def read_struct(p):
    p.readStructBegin(); val={}
    while True:
        _name,typ,fid=p.readFieldBegin()
        if typ==TType.STOP: break
        val[fid]=read_value(p,typ)
        p.readFieldEnd()
    p.readStructEnd()
    return val

def from_bytes(data):
    buff=TTransport.TMemoryBuffer(data)
    proto=TCompactProtocol.TCompactProtocol(buff)
    obj=read_struct(proto)
    return obj,buff.cstringio_buf.tell()

_snappy=None
_zstd=None

def decompress(payload, codec, expected_len):
    if codec==0:return payload
    if codec==1:
        global _snappy
        if _snappy is None:
            _snappy=ctypes.CDLL('libsnappy.so.1')
            _snappy.snappy_uncompress.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t)]
        dest=ctypes.create_string_buffer(expected_len)
        ln=ctypes.c_size_t(expected_len)
        a=ctypes.create_string_buffer(payload)
        result=_snappy.snappy_uncompress(a,len(payload),dest,ctypes.byref(ln))
        if result:raise RuntimeError(('snappy error',result))
        return dest.raw[:ln.value]
    if codec==6: # ZSTD
        global _zstd
        if _zstd is None:
            _zstd=ctypes.CDLL('libzstd.so.1')
            _zstd.ZSTD_decompress.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t]
            _zstd.ZSTD_decompress.restype=ctypes.c_size_t
        dest=ctypes.create_string_buffer(expected_len)
        a=ctypes.create_string_buffer(payload)
        result=_zstd.ZSTD_decompress(dest,expected_len,a,len(payload))
        if result>expected_len: raise RuntimeError('zstd failed')
        return dest.raw[:result]
    if codec==2:
        import gzip; return gzip.decompress(payload)
    raise NotImplementedError(f'compression codec {codec}')

def decode_uleb(data,pos):
    shift=0; n=0
    while True:
        v=data[pos];pos+=1
        n|=(v & 127)<<shift
        if v<128:return n,pos
        shift+=7

def hybrid_rle(data,n,bits):
    pos=0;out=[]
    while len(out)<n:
        h,pos=decode_uleb(data,pos)
        if not (h&1):
            run_len=h>>1
            k=(bits+7)//8
            v=int.from_bytes(data[pos:pos+k],'little') if k else 0
            pos+=k
            out.extend([v]*run_len)
        else:
            numgroups=h>>1
            packed=data[pos:pos+numgroups*bits]
            pos+=numgroups*bits
            if bits:
                b=int.from_bytes(packed,'little');mask=(1<<bits)-1
                out.extend((b>>(i*bits))&mask for i in range(numgroups*8))
            else:out.extend([0]*(numgroups*8))
    return out[:n]

def plain_strings(data,n):
    p=0;arr=[]
    for _ in range(n):
        sz=struct.unpack_from('<I',data,p)[0];p+=4
        arr.append(data[p:p+sz].decode('utf-8','replace'));p+=sz
    return arr

def levels_from_data(data,n,bitwidth,max_level=1,withlength=True):
    if max_level==0:return [0]*n,0
    if withlength:
        clen=struct.unpack_from('<I',data,0)[0]
        return hybrid_rle(data[4:4+clen],n,bitwidth),4+clen
    else:
        raise NotImplementedError

def read(path,verbose=False):
    with open(path,'rb') as f:
        f.seek(-8,2); metasz,magic=struct.unpack('<I4s',f.read(8))
        assert magic==b'PAR1'
        f.seek(-8-metasz,2)
        meta,_=from_bytes(f.read(metasz))
        if verbose:
            print('METADATA SUMMARY', {k:v if k not in (2,4) else '...' for k,v in meta.items()})
            print('SCHEMA',meta[2]); print('ROWGROUPS',len(meta[4]))
        schema=meta[2]
        columns=[x.get(4) for x in schema[1:]]
        rows=[]
        for rgn,rg in enumerate(meta[4]):
            rgrows=rg[3]; extracted={}
            for cc in rg[1]:
                cmeta=cc.get(3)
                if cmeta is None:continue
                name='.'.join(cmeta[3]);typeid=cmeta[1]; codec=cmeta[4]
                if typeid!=6:continue
                n=cmeta[5]
                if n != rgrows:raise ValueError('non-flat data unexpected')
                cstart = cmeta.get(11, cmeta[9])
                f.seek(cstart)
                values=[]; dictionary=None
                if verbose:print('COLUMN',name,'encoding',cmeta[2],'codec',codec,'num',n,'pos',cstart)
                while len(values)<n:
                    # Page header size variable; max safe > 100K
                    start=f.tell()
                    header,hsize=from_bytes(f.read(65536))
                    f.seek(start+hsize)
                    raw=f.read(header[3]); ptype=header[1]
                    if verbose:print('PAGE',ptype,'count',len(values),'sizes',header[2:4] if False else (header[2],header[3]),'pagefields',list(header))
                    if ptype==2:
                        data=decompress(raw,codec,header[2]); dictionary=plain_strings(data,header[7][1]);continue
                    if ptype==0:
                        h=header[5]; count=h[1]; enc=h[2]
                        data=decompress(raw,codec,header[2])
                        # optional schema: nullable if repetition_type==1
                        optional=next((s.get(3)==1 for s in schema[1:] if s.get(4)==name),False)
                        if optional:
                            levels,k=levels_from_data(data,count,1);data=data[k:]
                            nvalid=sum(x==1 for x in levels)
                        else:levels=None;nvalid=count
                        if enc in (0,): batch=plain_strings(data,nvalid)
                        elif enc in (2,8):
                            if dictionary is None:raise ValueError('missing dictionary')
                            bitwidth=data[0];ids=hybrid_rle(data[1:],nvalid,bitwidth)
                            batch=[dictionary[i] for i in ids]
                        else:raise NotImplementedError(('encoding',enc))
                        if levels is not None:
                            it=iter(batch);batch=[next(it) if x==1 else None for x in levels]
                        values.extend(batch)
                    elif ptype==3:
                        h=header[8];count=h[1];enc=h[4];deflen=h[5];replen=h[6]
                        if h.get(7,True):data=decompress(raw[deflen+replen:],codec,header[2]-deflen-replen)
                        else:data=raw[deflen+replen:]
                        optional=next((s.get(3)==1 for s in schema[1:] if s.get(4)==name),False)
                        if optional:
                            levels=hybrid_rle(raw[replen:replen+deflen],count,1)
                            nvalid=sum(x==1 for x in levels)
                        else:levels=None;nvalid=count
                        if enc==0:batch=plain_strings(data,nvalid)
                        elif enc in (2,8):
                            bitwidth=data[0];ids=hybrid_rle(data[1:],nvalid,bitwidth)
                            batch=[dictionary[i] for i in ids]
                        else:raise NotImplementedError(('encoding',enc))
                        if levels is not None:
                            it=iter(batch);batch=[next(it) if x==1 else None for x in levels]
                        values.extend(batch)
                    else:raise NotImplementedError(('page type',ptype))
                extracted[name]=values
            if verbose:print('RG',rgn,'rows',rgrows,'extracted cols',list(extracted))
            rows.extend({k:v[i] for k,v in extracted.items()} for i in range(rgrows))
        return rows,meta

if __name__=='__main__':
    import sys
    rows,meta=read(sys.argv[1],verbose='--verbose' in sys.argv)
    print('Records',len(rows))
    print('First',rows[0])
    print('Last',rows[-1])
    if '--export' in sys.argv:
        outfile=sys.argv[sys.argv.index('--export')+1]
        with open(outfile,'w') as f:
            for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
