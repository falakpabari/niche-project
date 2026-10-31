# Parallel ranged downloader (resumable by prefix), md5-verified. Usage: pdl.py manifest.tsv
import os, sys, hashlib, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
CH=64*1024*1024; WORKERS=12
def fetch(url,start,end,fd,tries=8):
    for t in range(tries):
        try:
            req=urllib.request.Request(url,headers={"Range":f"bytes={start}-{end}"})
            with urllib.request.urlopen(req,timeout=60) as r:
                pos=start
                while True:
                    b=r.read(1<<20)
                    if not b: break
                    os.pwrite(fd,b,pos); pos+=len(b)
                if pos==end+1: return True
        except Exception as e:
            time.sleep(3*(t+1))
    return False
for line in open(sys.argv[1]):
    key,md5,url=line.rstrip("\n").split("\t")
    r=urllib.request.Request(url,method="HEAD"); size=int(urllib.request.urlopen(r).headers["Content-Length"])
    have=os.path.getsize(key) if os.path.exists(key) else 0
    fd=os.open(key,os.O_RDWR|os.O_CREAT); os.ftruncate(fd,size)
    # a prefix of 'have' bytes is trusted only up to the last full chunk
    skip=(have//CH)*CH if have<size else size
    chunks=[(s,min(s+CH,size)-1) for s in range(skip,size,CH)]
    print(time.strftime("%T"),"start",key,size,"skip",skip,"chunks",len(chunks),flush=True)
    done=0
    with ThreadPoolExecutor(WORKERS) as ex:
        for ok in ex.map(lambda c:fetch(url,c[0],c[1],fd),chunks):
            done+=1
            if not ok: print("CHUNK FAILED",flush=True); sys.exit(1)
            if done%20==0: print(time.strftime("%T"),key,f"{done}/{len(chunks)} chunks",flush=True)
    os.close(fd)
    h=hashlib.md5()
    with open(key,"rb") as f:
        for b in iter(lambda:f.read(1<<24),b""): h.update(b)
    print(time.strftime("%T"),("OK " if h.hexdigest()==md5 else "MD5 MISMATCH ")+key,flush=True)
print(time.strftime("%T"),"ALL DONE",flush=True)
