def gate(ok, label):
    if not ok:
        raise RuntimeError(label)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8388608), b""):
            h.update(b)
    return h.hexdigest()

def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()

def load(p):
    return Path(p).read_text(encoding="utf-8")

def js(p):
    return json.loads(load(p))

def save(p, obj):
    Path(p).write_text(
        json.dumps(obj, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

def arg(cmd, k, default=None):
    return cmd[cmd.index(k)+1] if k in cmd else default

def setarg(cmd, k, v):
    gate(cmd.count(k) <= 1, "DUPLICATE_FLAG:" + k)
    if k in cmd:
        cmd[cmd.index(k)+1] = str(v)
    else:
        cmd.extend([k, str(v)])

def normalized(req):
    d = {k:v for k,v in req.items() if k != "model"}
    d.setdefault("stream", False)
    return d

def content(response):
    return response["choices"][0]["message"].get("content") or ""

def inventory(p):
    paths = [p] if p.is_file() else sorted(p.glob("*.safetensors"))
    return [
        [str(x.resolve()), x.stat().st_size,
         x.stat().st_ino, x.stat().st_mtime_ns]
        for x in paths
    ]

def smi(query, apps=False):
    flag = "--query-compute-apps=" if apps else "--query-gpu="
    out = subprocess.check_output(
        ["nvidia-smi", flag+query, "--format=csv,noheader,nounits"],
        text=True, timeout=15
    )
    return [[x.strip() for x in row]
            for row in csv.reader(out.splitlines())]

def gpu():
    return {
        int(r[0]): {
            "uuid":r[1], "name":r[2],
            "memory_mib":int(r[3]), "total_mib":int(r[4]),
            "utilization_pct":r[5], "temperature":r[6],
            "power_w":r[7]
        }
        for r in smi(
            "index,uuid,name,memory.used,memory.total,"
            "utilization.gpu,temperature.gpu,power.draw"
        )
    }

def apps():
    return [
        {"pid":int(r[0]), "uuid":r[1], "memory_mib":r[2]}
        for r in smi("pid,gpu_uuid,used_gpu_memory", True)
        if r and r[0].isdigit()
    ]

def external(proc):
    result = []
    for x in apps():
        try:
            if os.getpgid(x["pid"]) != proc.pid:
                result.append(x)
        except ProcessLookupError:
            pass
    return result

def idle():
    for _ in range(15):
        g = gpu()
        gate(
            set(g) == {0,1,2,3}
            and all("L20" in x["name"] for x in g.values()),
            "GPU_INVENTORY"
        )
        if not apps() and all(x["memory_mib"] <= 1024 for x in g.values()):
            return g
        time.sleep(2)
    raise RuntimeError("GPU_BUSY")

def http(url, payload=None, timeout=5):
    req = urllib.request.Request(
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type":"application/json"}
    )
    with OPENER.open(req, timeout=timeout) as f:
        return json.loads(f.read())

def monitor(path, proc, stop, samples, errors):
    previous = None
    with path.open("w", encoding="utf-8") as f:
        while not stop.is_set():
            try:
                cpu = list(map(int, Path("/proc/stat").read_text()
                               .splitlines()[0].split()[1:9]))
                total, waiting = sum(cpu), cpu[3]+cpu[4]
                util = None
                if previous and total > previous[0]:
                    util = 100*(1-(waiting-previous[1])/(total-previous[0]))
                previous = (total, waiting)
                row = dict(
                    epoch=time.time(), gpus=gpu(),
                    external_compute=external(proc),
                    host_cpu_utilization_pct=util,
                    loadavg=list(os.getloadavg())
                )
                samples.append(row)
                f.write(json.dumps(row)+"\n")
                f.flush()
            except Exception as exc:
                errors.append(repr(exc))
            stop.wait(0.5)

def shutdown(proc):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=15)

def run(c,role,eager,index):
    d = data[c]
    g = idle()
    gpus = d["gpus"]

    folder = W/(c+"__"+role)
    folder.mkdir()

    result = dict(
        config=c, role=role, eager=eager,
        backend="VLLM", artifact=d["artifact"],
        gpu_ids=gpus, gpu_count=len(gpus),
        warmup=0, measured=0, status="HOLD"
    )

    proc = thread = None
    stop = threading.Event()
    samples, errors, measured = [], [], []

    print("\n"+"="*100)
    print(f"CONDITION_PROGRESS={index}/12 | {c} | {role}")
    print(f"GPU={gpus} | EAGER={eager}")

    try:
        gate(inventory(Path(d["artifact"]))==d["identity"],"ARTIFACT_CHANGED")

        with socket.socket() as s:
            s.bind(("127.0.0.1",0))
            port=s.getsockname()[1]

        cmd = list(d["command"])
        setarg(cmd,"--port",port)
        setarg(cmd,"--gpu-memory-utilization","0.90")
        setarg(cmd,"--seed",42)
        setarg(cmd,"--max-num-seqs",1)
        setarg(cmd,"--kv-cache-memory-bytes",d["cache_bytes"])

        if not eager and "--enforce-eager" in cmd:
            cmd.remove("--enforce-eager")

        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=",".join(map(str,gpus)),
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            VLLM_WORKER_MULTIPROC_METHOD="spawn",
            PYTHONPATH=str(SHIM),
            LD_PRELOAD=str(PRELOAD),
            PYTHONDONTWRITEBYTECODE="1"
        )

        save(folder/"Protocol.json",{
            **{k:v for k,v in d.items() if k!="rows"},
            "measurement_command":cmd,
            "role":role,
            "measurement_eager":eager,
            "engine_seed":42,
            "gpu_memory_utilization":0.90,
            "max_num_seqs":1,
            "context":8192,
            "environment":{
                k:env[k] for k in (
                    "CUDA_VISIBLE_DEVICES","CUDA_DEVICE_ORDER",
                    "PYTHONPATH","LD_PRELOAD",
                    "VLLM_WORKER_MULTIPROC_METHOD",
                    "HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE"
                )
            }
        })

        subprocess.run(
            ["/usr/bin/python3","-c","import xml.parsers.expat"],
            env=env, check=True, timeout=30
        )

        lp = folder/"Server.log"

        with lp.open("w") as log:
            proc = subprocess.Popen(
                cmd,cwd=R,env=env,
                stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True
            )

            COUNTS["model_starts"]+=1

            thread=threading.Thread(
                target=monitor,
                args=(folder/"GPU_Host_Samples.jsonl",
                      proc,stop,samples,errors),
                daemon=True
            )
            thread.start()

            base=f"http://127.0.0.1:{port}"
            deadline=time.monotonic()+900
            ready=False

            while time.monotonic()<deadline:
                gate(proc.poll() is None,"SERVER_EXIT")
                try:
                    ids={x["id"] for x in http(base+"/v1/models")["data"]}
                    if arg(cmd,"--served-model-name") in ids:
                        ready=True
                        break
                except Exception:
                    pass
                time.sleep(2)

            gate(ready,"SERVER_READY_TIMEOUT")

            logs=lp.read_text(errors="replace")

            engines=[
                x for x in logs.splitlines()
                if "Initializing a V1 LLM engine (v0.22.1)" in x
            ]
            gate(bool(engines),"ENGINE_LOG_MISSING")

            for key in (
                "max_seq_len=8192","seed=42",
                f"enforce_eager={eager}",
                f"tensor_parallel_size={len(gpus)}"
            ):
                gate(
                    re.search(r"(?<!\w)"+re.escape(key)+r"(?=[,\s)]|$)",
                              engines[-1]) is not None,
                    "ENGINE_MISMATCH:"+key
                )

            args_lines=[
                x for x in logs.splitlines()
                if "non-default args:" in x
            ]
            gate(bool(args_lines),"ARGS_LOG_MISSING")

            actual=ast.literal_eval(
                args_lines[-1].split("non-default args:",1)[1].strip()
            )
            gate(float(actual.get("gpu_memory_utilization",-1))==0.9,
                 "ACTUAL_GPU_MEMORY")
            gate(int(actual.get("max_num_seqs",-1))==1,
                 "ACTUAL_MAX_SEQS")

            own=set()
            for a in apps():
                try:
                    if os.getpgid(a["pid"])==proc.pid:
                        own.add(a["uuid"])
                except ProcessLookupError:
                    pass

            gate(own=={g[i]["uuid"] for i in gpus},"GPU_BINDING")
            print("SERVER_READY=PASS")
            gate(
                int(actual.get("kv_cache_memory_bytes",-1))
                == d["cache_bytes"],
                "ACTUAL_CACHE_BYTES"
            )

            caps = re.findall(
                r"GPU KV cache size:\s*([\d,]+)\s*tokens",
                logs
            )

            gate(bool(caps),"KV_CAPACITY_LOG_MISSING")

            capacity = int(caps[-1].replace(",",""))

            result["kv_cache_capacity_tokens"] = capacity
            result["kv_cache_memory_bytes_per_gpu"] = d["cache_bytes"]

            gate(
                CTX <= capacity <= MAX_CAPACITY,
                "KV_CAPACITY_OUTSIDE_TARGET:" + str(capacity)
            )

            print("ACTUAL_KV_CAPACITY=" + str(capacity))
            print("ACTUAL_ENGINE_SETTINGS=PASS")

            with (folder/"Raw_Requests.jsonl").open("w",encoding="utf-8") as f:
                for i,old in enumerate(d["rows"],1):
                    gate(proc.poll() is None,"SERVER_EXIT_DURING_REQUEST")
                    gate(not external(proc),"EXTERNAL_COMPUTE")

                    payload=dict(old["request"])
                    payload.setdefault("stream",False)
                    phase=str(old["phase"]).lower()

                    COUNTS["generation_requests"]+=1
                    started=time.time()
                    t0=time.perf_counter()

                    try:
                        response=http(base+"/v1/chat/completions",payload,900)
                    except Exception as exc:
                        f.write(json.dumps({
                            "index":i,"phase":phase,
                            "request":payload,"error":repr(exc)
                        })+"\n")
                        f.flush()
                        raise

                    elapsed=time.perf_counter()-t0
                    ended=time.time()

                    choice=response["choices"][0]
                    tokens=int(response["usage"]["completion_tokens"])
                    finish=choice.get("finish_reason")
                    answer=content(response)

                    row=dict(
                        index=i,phase=phase,request=payload,response=response,
                        started_epoch=started,ended_epoch=ended,
                        elapsed_sec=elapsed,completion_tokens=tokens,
                        finish_reason=finish,stop_reason=choice.get("stop_reason"),
                        content_nonempty=bool(answer.strip()),
                        same_output_as_source=answer==content(old["response"])
                    )

                    f.write(json.dumps(row,ensure_ascii=False)+"\n")
                    f.flush()

                    gate(tokens>0 and elapsed>0,"INVALID_USAGE")
                    gate(finish in ("stop","length"),"INVALID_FINISH")
                    gate(bool(answer.strip()) or finish=="length","EMPTY_STOP")

                    result[phase]+=1
                    COUNTS[phase+"_completed"]+=1

                    if phase=="measured":
                        measured.append(row)

                    print(
                        f"{c} | {role} | {phase.upper()}={result[phase]} | "
                        f"TOKENS={tokens} | SEC={elapsed:.4f} | "
                        f"TPS={tokens/elapsed:.2f} | FINISH={finish} | "
                        f"REQUEST_PROGRESS={COUNTS['generation_requests']}/156"
                    )

            gate(result["warmup"]==3 and result["measured"]==10,
                 "REQUEST_COUNT")

            result["status"]="MEASURED_REVIEW_PENDING"

    except Exception as exc:
        result["error"]=repr(exc)
        print("CONDITION_HOLD="+repr(exc))

    finally:
        stop.set()
        if thread:
            thread.join(timeout=20)
        shutdown(proc)
        print("SERVER_STOPPED="+c+"__"+role)

    if measured:
        begin=measured[0]["started_epoch"]
        end=measured[-1]["ended_epoch"]

        window=[s for s in samples if begin<=s["epoch"]<=end]
        peaks={
            str(i):max(s["gpus"][i]["memory_mib"] for s in window)
            for i in gpus
        } if window else {}

        elapsed=sum(x["elapsed_sec"] for x in measured)
        tokens=sum(x["completion_tokens"] for x in measured)
        caps=[x for x in measured if x["finish_reason"]=="length"]

        result.update(
            mean_observed_latency_sec=elapsed/len(measured),
            total_completion_tokens=tokens,
            observed_completion_tokens_per_sec=tokens/elapsed,
            mean_completion_tokens=tokens/len(measured),
            gpu_seconds_per_request_proxy=elapsed/len(measured)*len(gpus),
            native_stop_count=sum(x["finish_reason"]=="stop" for x in measured),
            length_count=len(caps),
            capped_content_nonempty=sum(x["content_nonempty"] for x in caps),
            empty_stop_count=sum(
                x["finish_reason"]=="stop" and not x["content_nonempty"]
                for x in measured
            ),
            sampled_peak_per_gpu_mib=peaks,
            max_single_gpu_peak_mib=max(peaks.values()) if peaks else None,
            sum_of_device_peaks_mib=sum(peaks.values()) if peaks else None,
            gpu_sample_count=len(window)*len(gpus),
            external_compute_samples=sum(bool(x["external_compute"]) for x in samples),
            same_output_as_source=sum(x["same_output_as_source"] for x in measured),
            raw_sha256=sha(folder/"Raw_Requests.jsonl"),
            gpu_samples_path=str(folder/"GPU_Host_Samples.jsonl"),
            gpu_samples_sha256=sha(folder/"GPU_Host_Samples.jsonl")
        )

        if not window:
            errors.append("NO_GPU_SAMPLES")
        if caps:
            errors.append("CAP_HIT_REVIEW_REQUIRED")
        if result["external_compute_samples"]:
            errors.append("EXTERNAL_COMPUTE")

    result["measurement_issues"]=errors

    if errors and result["status"]=="MEASURED_REVIEW_PENDING":
        result["status"]="HOLD_MEASUREMENT_REVIEW"

    save(folder/"result.json",result)
    print("RESULT="+json.dumps(result,ensure_ascii=False))
    return result