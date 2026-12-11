# -*- coding: utf-8 -*-
r"""
Real-time dual-graph monitor for the Grid IDS demo (run on YOUR PC).

Top graph : grid frequency (Hertz) over time, with the safe band shaded.
Bottom    : CPU hardware-performance-counter sample rate (samples per second)
            for all four processor cores, over time.

Required one-time setup on the RTServer, in order:
    1) Start the grid simulator, redirecting its scope to the log:
         cd /root/ieee14_sim && nohup taskset -c 2 ./ieee14_sim >/tmp/sim.log 2>&1 &
    2) Start the background readings writer (refreshes a small status file once a
       second -- this is what makes readings reliable on this server; see the
       note below on why):
         nohup sh /root/readings_writer.sh >/dev/null 2>&1 &

Then, on your PC:
    python live_monitor.py                 # opens a live window (screenshot this)
    python live_monitor.py --record 90 out.png   # headless: record 90 s -> PNG

While it runs, launch/stop attacks on the server and watch the graphs move:
    RTServer:  sh /root/attack_cpu.sh 1          (inflate core 1)
    RTServer:  ATTACK_ON=1 ATTACK_BIAS=0.20 ATTACK_WORK=50000 taskset -c 2 ./ieee14_sim

NOTE on update speed: this RTServer's sshd has GSSAPIAuthentication enabled
without working Kerberos infrastructure, which adds roughly 20 seconds to
EVERY fresh SSH connection (a well-known SSH slowness cause). Since each
reading here opens a fresh connection (the one pattern proven reliable
against this particular server), the graph updates roughly every ~20
seconds rather than every 1 second. For a screenshot-based demo this is
still entirely usable -- launch an attack, wait under a minute, screenshot
the visible change. The real fix is a one-line server-side sshd_config
change (GSSAPIAuthentication no) plus an sshd restart, which was not
applied here since restarting sshd remotely carries a small risk of
temporarily losing SSH access -- ask if you want that done.
"""
import os; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
import sys, time, re, collections
import paramiko

HOST="172.16.10.102"; USER="root"; PASS=os.environ.get("RTSERVER_PASS", "")
_KEX=["diffie-hellman-group1-sha1","diffie-hellman-group14-sha1","diffie-hellman-group-exchange-sha1"]
_KEYS=["ssh-rsa","ssh-dss"]; _CIPH=["aes128-cbc","aes256-cbc","3des-cbc"]
def _patch():
    T=paramiko.Transport
    for a in reversed(_KEX):
        if a in T._kex_info and a not in T._preferred_kex: T._preferred_kex=(a,)+tuple(T._preferred_kex)
    for a in reversed(_KEYS):
        if a in T._key_info and a not in T._preferred_keys: T._preferred_keys=(a,)+tuple(T._preferred_keys)
    for a in reversed(_CIPH):
        if a in T._cipher_info and a not in T._preferred_ciphers: T._preferred_ciphers=(a,)+tuple(T._preferred_ciphers)
def connect(retries=3):
    _patch()
    last=None
    for attempt in range(retries):
        c=paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            c.connect(HOST,username=USER,password=PASS,timeout=30,banner_timeout=45,auth_timeout=45,
                      look_for_keys=False,allow_agent=False)
            return c
        except Exception as e:
            last=e
            try: c.close()
            except Exception: pass
            if attempt<retries-1: time.sleep(5)
    raise last

def robust_read(retries=5):
    """Take one reading over a BRAND-NEW, short-lived SSH connection each time --
    matching the connect-run-close pattern (sshx.py) that has proven reliable against
    this old RTServer all session. A single kept-open connection polled once per
    second was found to go silently dead after the first read, so we don't do that."""
    last=None
    for attempt in range(retries):
        c=None
        try:
            c=connect(retries=1)
            result=read_once(c)
            c.close()
            return result
        except Exception as e:
            last=e
            if c is not None:
                try: c.close()
                except Exception: pass
            time.sleep(1)
    raise last

# A background writer on the server (readings_writer.sh) continuously refreshes
# /tmp/live_readings.txt once per second with per-core CPU jiffies + frequency.
# We just "cat" that file -- a plain file read, the one SSH operation that has
# proven reliable all session (unlike a synchronous multi-stage grep/compute
# exec_command, which was found to hang unpredictably on this old server).
READ_CMD="cat /tmp/live_readings.txt 2>&1"

def read_once(cli):
    """Return (list-of-4 [busy_jiffies,total_jiffies] pairs, freq)."""
    i,o,e=cli.exec_command(READ_CMD,timeout=20)
    out=o.read().decode("utf-8","replace").splitlines()
    e.read()  # drain stderr too, defensively
    stats=[[0,0]]*4; freq=float("nan"); seen_freq=False
    for ln in out:
        ln=ln.strip()
        if ln=="FREQ": seen_freq=True; continue
        if seen_freq:
            if ln.startswith("G1:"):
                try: freq=float(ln[3:])
                except: pass
            continue
        if ln.startswith("cpu"):
            parts=ln.split()
            try:
                idx=int(parts[0][3:])
                vals=[int(x) for x in parts[1:]]
                total=sum(vals); idle=vals[3] if len(vals)>3 else 0
                busy=total-idle
                if 0<=idx<4: stats[idx]=[busy,total]
            except: pass
    return stats, freq

CORE_COLORS=["#b4362f","#1f6f8b","#b3641b","#2f7d4f"]
CORE_NAMES=["Processor core 0","Processor core 1","Processor core 2","Processor core 3"]

def build_axes(plt):
    fig,(axf,axh)=plt.subplots(2,1,figsize=(11,7.2),dpi=110,gridspec_kw={"height_ratios":[1,1.15]})
    fig.suptitle("Real-time grid frequency and per-core processor utilization",
                 fontsize=15,fontweight="bold")
    # frequency axis
    axf.set_title("Grid frequency at generator 1",fontsize=12)
    axf.set_xlabel("Elapsed time (seconds)",fontsize=12)
    axf.set_ylabel("Grid frequency (Hertz)",fontsize=12)
    axf.set_ylim(58.8,61.6)
    axf.axhspan(59.5,60.5,color="#2f7d4f",alpha=0.10)
    axf.axhline(60.0,color="#6b7890",lw=1,ls=":")
    axf.axhline(59.5,color="#b3641b",lw=1.2,ls="--")
    axf.axhline(60.5,color="#b3641b",lw=1.2,ls="--")
    axf.text(0.2,60.52,"Upper safe limit (60.5 Hertz)",fontsize=9,color="#b3641b")
    axf.text(0.2,59.36,"Lower safe limit (59.5 Hertz)",fontsize=9,color="#b3641b")
    # per-core utilization axis
    axh.set_title("Processor utilization per core (the attacked core rises)",fontsize=12)
    axh.set_xlabel("Elapsed time (seconds)",fontsize=12)
    axh.set_ylabel("Processor core utilization (percent)",fontsize=12)
    axh.set_ylim(0,105)
    fig.tight_layout(rect=[0,0,1,0.96])
    return fig,axf,axh

def run_live(record_seconds=None, out_png=None):
    import matplotlib
    if record_seconds is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("Taking first reading from RTServer...")
    prev,_=robust_read(); t0=time.time()
    print("Live monitor running. Close the plot window (or Ctrl+C) to stop.")
    ts=collections.deque(maxlen=600)
    fq=collections.deque(maxlen=600)
    cc=[collections.deque(maxlen=600) for _ in range(4)]

    fig,axf,axh=build_axes(plt)
    fline,=axf.plot([],[],color="#1d4e63",lw=2.2,label="Generator 1 frequency")
    axf.legend(loc="upper left",fontsize=10)
    hlines=[axh.plot([],[],color=CORE_COLORS[i],lw=1.8,label=CORE_NAMES[i])[0] for i in range(4)]
    axh.legend(loc="upper left",fontsize=10,ncol=2)

    if record_seconds is None:
        plt.ion(); plt.show()

    start=time.time()
    while True:
        time.sleep(1.0)
        try:
            cur,freq=robust_read()
        except Exception as e:
            print("Warning: could not reach RTServer this tick (%s); retrying..." % e)
            continue
        t=time.time()-t0
        ts.append(t); fq.append(freq)
        for i in range(4):
            dbusy=cur[i][0]-prev[i][0]; dtot=cur[i][1]-prev[i][1]
            util=100.0*dbusy/dtot if dtot>0 else 0.0
            cc[i].append(max(0.0,min(100.0,util)))
        prev=cur

        ts_l=list(ts); fq_l=list(fq)
        fline.set_data(ts_l,fq_l)
        xmax=max(ts_l) if ts_l else 1
        axf.set_xlim(0,max(10,xmax)); axh.set_xlim(0,max(10,xmax))
        for i in range(4): hlines[i].set_data(ts_l,list(cc[i]))

        if record_seconds is None:
            fig.canvas.draw_idle(); fig.canvas.flush_events()
            if not plt.fignum_exists(fig.number): break
        else:
            if time.time()-start>=record_seconds: break

    if record_seconds is not None:
        path=out_png or "live_monitor.png"
        fig.savefig(path,facecolor="white"); print("saved",path)

if __name__=="__main__":
    if "--record" in sys.argv:
        i=sys.argv.index("--record")
        secs=int(sys.argv[i+1]) if len(sys.argv)>i+1 else 30
        png=sys.argv[i+2] if len(sys.argv)>i+2 else "live_monitor.png"
        run_live(record_seconds=secs,out_png=png)
    else:
        run_live()
