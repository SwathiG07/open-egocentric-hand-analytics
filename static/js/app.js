document.addEventListener("DOMContentLoaded", () => {
  const socket = io();

  // ── DOM refs ────────────────────────────────────────────────────────────
  const statusDot    = document.getElementById("status-dot");
  const statusText   = document.getElementById("status-text");
  const progressFill = document.getElementById("progress-fill");
  const progressLabel= document.getElementById("progress-label");

  const uploadZone = document.getElementById("upload-zone");
  const videoInput = document.getElementById("video-input");
  const btnWebcam = document.getElementById("btn-webcam");
  const fileChip   = document.getElementById("file-chip");
  const fileName   = document.getElementById("file-name");
  const clearFile  = document.getElementById("clear-file");
  const btnStart   = document.getElementById("btn-start");
  const btnStop    = document.getElementById("btn-stop");
  const btnExport  = document.getElementById("btn-export");

  const phOrig = document.getElementById("ph-orig");
  const vidOrig= document.getElementById("vid-orig");
  const phAi   = document.getElementById("ph-ai");
  const imgAi  = document.getElementById("img-ai");
  const vidAi  = document.getElementById("vid-ai");
  const canvasTraj = document.getElementById("canvas-traj");
  const btnToggleTraj = document.getElementById("btn-toggle-traj");
  const currentTaskBadge = document.getElementById("current-task-badge");
  const badgeLive = document.getElementById("badge-live");

  const phDepth       = document.getElementById("ph-depth");
  const vidDepthLive  = document.getElementById("vid-depth-live");
  const vidDepth      = document.getElementById("vid-depth");
  const depthLive     = document.getElementById("depth-live");
  const depthMetrics  = document.getElementById("depth-metrics-overlay");
  const dmAvg         = document.getElementById("dm-avg");
  const dmScene       = document.getElementById("dm-scene");
  const btnDepthMode  = document.getElementById("btn-depth-mode");

  const tlFill    = document.getElementById("tl-fill");
  const tlPct     = document.getElementById("tl-pct");
  const tlCurrent = document.getElementById("tl-current");
  const logBody   = document.getElementById("log-body");

  let videoPath  = null;
  let running    = false;
  let doneCount  = 0;
  let webcamMode = false;
  let webcamStream = null;
  let webcamRecorder = null;
  let webcamChunks = [];
  let currentSessionName = null;
  let aiTimelineBound = false;
  let overlayMode = false;
  let showTrajectories = false;
  const TOTAL    = 10;

  // IMU Charts
  let chartAccel = null, chartVel = null, chartEnergy = null;
  const maxChartPoints = 100;
  
  function createChart(ctx, title, labels) {
    if (!ctx) return null;
    const colors = ['rgba(176,38,255,1)', 'rgba(0,229,255,1)', 'rgba(0,230,118,1)'];
    const datasets = labels.map((lbl, i) => ({
      label: lbl,
      data: [],
      borderColor: colors[i],
      borderWidth: 2,
      tension: 0.3,
      pointRadius: 0
    }));
    return new Chart(ctx, {
      type: 'line',
      data: { labels: [], datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        scales: {
          x: { display: false },
          y: { grid: { color: 'rgba(255,255,255,0.05)' }, ticks: { color: 'rgba(255,255,255,0.5)' } }
        },
        plugins: {
          legend: { labels: { color: 'rgba(255,255,255,0.7)', font: { size: 10 } } }
        }
      }
    });
  }

  function initCharts() {
    if (chartAccel) chartAccel.destroy();
    if (chartVel) chartVel.destroy();
    if (chartEnergy) chartEnergy.destroy();
    
    chartAccel = createChart(document.getElementById('chart-accel'), 'Acceleration', ['Acc X', 'Acc Y', 'Magnitude']);
    chartVel = createChart(document.getElementById('chart-vel'), 'Velocity', ['Vel X', 'Vel Y']);
    chartEnergy = createChart(document.getElementById('chart-energy'), 'Energy', ['Motion Energy', 'Jerk']);
  }
  
  function updateIMUCharts(data, isReplacement = false) {
    if (!chartAccel || !chartVel || !chartEnergy) return;
    
    if (isReplacement && Array.isArray(data)) {
      chartAccel.data.labels = []; chartVel.data.labels = []; chartEnergy.data.labels = [];
      [chartAccel, chartVel, chartEnergy].forEach(c => c.data.datasets.forEach(ds => ds.data = []));
      
      data.forEach((imuData) => {
         if (!imuData) return;
         const timeLabel = ""; 
         chartAccel.data.labels.push(timeLabel);
         chartAccel.data.datasets[0].data.push(imuData.acc_x);
         chartAccel.data.datasets[1].data.push(imuData.acc_y);
         chartAccel.data.datasets[2].data.push(imuData.acc_mag);
         
         chartVel.data.labels.push(timeLabel);
         chartVel.data.datasets[0].data.push(imuData.vel_x);
         chartVel.data.datasets[1].data.push(imuData.vel_y);
         
         chartEnergy.data.labels.push(timeLabel);
         chartEnergy.data.datasets[0].data.push(imuData.energy);
         chartEnergy.data.datasets[1].data.push(imuData.jerk);
      });
      chartAccel.update('none'); chartVel.update('none'); chartEnergy.update('none');
    } else {
      const imuData = data;
      const timeLabel = new Date().toLocaleTimeString();
      
      const pushData = (chart, vals) => {
        chart.data.labels.push(timeLabel);
        if (chart.data.labels.length > maxChartPoints) chart.data.labels.shift();
        vals.forEach((v, i) => {
          chart.data.datasets[i].data.push(v);
          if (chart.data.datasets[i].data.length > maxChartPoints) chart.data.datasets[i].data.shift();
        });
        chart.update('none');
      };

      pushData(chartAccel, [imuData.acc_x, imuData.acc_y, imuData.acc_mag]);
      pushData(chartVel, [imuData.vel_x, imuData.vel_y]);
      pushData(chartEnergy, [imuData.energy, imuData.jerk]);
    }
  }
  
  // Toggle Depth Overlay Mode
  if (btnDepthMode) {
    btnDepthMode.addEventListener("click", () => {
      overlayMode = !overlayMode;
      btnDepthMode.textContent = "Overlay: " + (overlayMode ? "ON" : "OFF");
      if (overlayMode) {
        phDepth.classList.add("overlay-mode");
      } else {
        phDepth.classList.remove("overlay-mode");
      }
    });
  }

  // ── Helpers ─────────────────────────────────────────────────────────────
  function setStatus(label, dotClass) {
    statusText.textContent = label;
    statusDot.className = "dot " + dotClass;
  }

  function stopWebcamPreview() {
    if (webcamRecorder && webcamRecorder.state !== "inactive") {
      try { webcamRecorder.stop(); } catch (_) {}
    }
    webcamRecorder = null;
    webcamChunks = [];
    if (webcamStream) {
      webcamStream.getTracks().forEach(track => track.stop());
      webcamStream = null;
    }
    webcamMode = false;
    btnWebcam.classList.remove("active");
    if (vidOrig) {
      vidOrig.srcObject = null;
    }
  }

  async function startWebcamPreview() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("This browser does not support webcam capture.");
    }
    if (webcamStream) return webcamStream;
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    webcamMode = true;
    btnWebcam.classList.add("active");
    phOrig.classList.add("hidden");
    vidOrig.classList.remove("hidden");
    vidOrig.srcObject = webcamStream;
    await vidOrig.play().catch(() => {});
    setStatus("Webcam Ready", "dot-running");
    log("Webcam preview started.", "success");
    return webcamStream;
  }

  async function captureWebcamClip(durationMs = 5000) {
    await startWebcamPreview();
    const candidates = [
      "video/webm;codecs=vp9",
      "video/webm;codecs=vp8",
      "video/webm"
    ];
    const mimeType = candidates.find(m => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || "";
    webcamChunks = [];

    return await new Promise((resolve, reject) => {
      try {
        webcamRecorder = mimeType ? new MediaRecorder(webcamStream, { mimeType }) : new MediaRecorder(webcamStream);
      } catch (err) {
        reject(err);
        return;
      }

      webcamRecorder.ondataavailable = ev => {
        if (ev.data && ev.data.size > 0) webcamChunks.push(ev.data);
      };
      webcamRecorder.onerror = ev => reject(ev.error || new Error("Webcam recording failed."));
      webcamRecorder.onstop = () => {
        const blob = new Blob(webcamChunks, { type: webcamRecorder.mimeType || "video/webm" });
        resolve(blob);
      };

      webcamRecorder.start();
      setTimeout(() => {
        if (webcamRecorder && webcamRecorder.state !== "inactive") {
          webcamRecorder.stop();
        }
      }, durationMs);
    });
  }

  function formatVideoStamp(ms, frameId) {
    if (Number.isFinite(ms)) {
      const total = Math.max(0, ms / 1000);
      const h = Math.floor(total / 3600);
      const m = Math.floor((total % 3600) / 60);
      const s = (total % 60).toFixed(3).padStart(6, "0");
      return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${s}`;
    }
    if (Number.isFinite(frameId)) return `F${frameId}`;
    return new Date().toLocaleTimeString([], {hour12:false});
  }

  function appendLogLine(msg, level, stamp, badgeText) {
    const el = document.createElement("div");
    el.className = "log-line " + (level || "info");
    const ts = stamp || new Date().toLocaleTimeString([], {hour12:false});
    const badge = badgeText ? `<span class="log-badge ${level || "info"}">${badgeText}</span>` : "";
    el.innerHTML = `<span class="ts">[${ts}]</span> ${badge} <span class="log-msg">${msg}</span>`;
    logBody.appendChild(el);
    logBody.scrollTop = logBody.scrollHeight;
  }

  function log(msg, level) {
    appendLogLine(msg, level);
  }

  function updateProgress() {
    const pct = Math.round((doneCount / TOTAL) * 100);
    progressFill.style.width = pct + "%";
    tlFill.style.width       = pct + "%";
    tlPct.textContent        = pct + "%";
    progressLabel.textContent = running ? `${doneCount}/${TOTAL} modules` : (pct === 100 ? "Complete" : "Idle");
  }

  function resetModules() {
    document.querySelectorAll(".module-list li").forEach(li => {
      li.className = "";
    });
    
    document.querySelectorAll(".ann-entry.current-run").forEach(e => {
        e.classList.remove("current-run");
        e.style.opacity = "0.5";
    });
    if (logBody.children.length > 0) {
        const div = document.createElement("div");
        div.innerHTML = `<div style="text-align:center; color: #888; font-size: 0.75rem; margin: 10px 0; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 10px;">--- NEW PIPELINE RUN ---</div>`;
        logBody.appendChild(div);
        logBody.scrollTop = logBody.scrollHeight;
    }
    
    liveCumulativeObjs.clear();
    liveCumulativeInts.clear();
    
    initCharts();
  }

  // ── Socket events ──────────────────────────────────────────────────────
  socket.on("connect", () => log("Connected to server.", "success"));
  socket.on("disconnect", () => { log("Disconnected.", "error"); setStatus("Offline", "dot-error"); });

  socket.on("log_event", d => {
    log(d.message, d.level);
    tlCurrent.textContent = d.message;
  });

  let annotationCount = 0;
  let liveCumulativeObjs = new Map();
  let liveCumulativeInts = new Map();
  const annLiveDot = document.getElementById("ann-live-dot");
  const annCount = document.getElementById("ann-count");

  function addAnnotation(stamp, badgeClass, badgeLabel, descHtml) {
    annotationCount++;
    const el = document.createElement("div");
    const typeClass = "ann-" + badgeClass;
    el.className = `ann-entry ${typeClass} current-run`;
    el.innerHTML = `
      <span class="ann-time">[${stamp}]</span>
      <span class="ann-badge ${badgeClass}">${badgeLabel}</span>
      <span class="ann-desc">${descHtml}</span>
    `;
    logBody.appendChild(el);
    logBody.scrollTop = logBody.scrollHeight;
    if (annCount) annCount.textContent = annotationCount + " events";
  }

  function renderActiveObjects(objs) {
    const container = document.getElementById("active-objs-body");
    if (!container) return;
    
    // Sort descending by confidence, then alphabetical
    const sorted = [...objs].sort((a, b) => {
      if (b.conf !== a.conf) return b.conf - a.conf;
      return a.name.localeCompare(b.name);
    });
    
    // Remove duplicates keeping highest confidence (in case detector outputs multiple of same class)
    const unique = [];
    const seen = new Set();
    for (const obj of sorted) {
      if (!seen.has(obj.name)) {
        seen.add(obj.name);
        unique.push(obj);
      }
    }
    
    if (unique.length === 0) {
      container.innerHTML = `<div class="vc-placeholder" style="flex: 1; min-height: 50px; font-size: 0.75rem;"><p>No active objects</p></div>`;
      return;
    }
    
    container.innerHTML = unique.map(o => `
      <div class="ao-item">
        <span class="ao-name">${o.name}</span>
        <span class="ao-conf">${Math.round(o.conf * 100)}%</span>
      </div>
    `).join("");
  }

  function renderActiveInteractions(ints) {
    const container = document.getElementById("active-ints-body");
    if (!container) return;
    
    if (!ints || ints.length === 0) {
      container.innerHTML = `<div class="vc-placeholder" style="flex: 1; min-height: 50px; font-size: 0.75rem;"><p>No active interactions</p></div>`;
      return;
    }
    
    // Sort by confidence
    const sorted = [...ints].sort((a, b) => b.conf - a.conf);
    
    container.innerHTML = sorted.map(i => {
      let text = `<strong>${i.hand}</strong> hand ${i.action}`;
      if (i.object && i.object !== "unknown") {
         if (i.action === "holding" || i.action === "cutting" || i.action === "using") {
            text += ` <strong>${i.object}</strong>`;
         } else if (i.action === "transferring" || i.action === "placing") {
            text += ` into <strong>${i.object}</strong>`;
         } else {
            text += ` <strong>${i.object}</strong>`;
         }
      }
      return `
      <div class="ao-item" style="border-color: rgba(0,230,118,0.2);">
        <span class="ao-name" style="text-transform: none; font-weight: normal; font-size: 0.75rem; color: #ccc;">${text}</span>
      </div>
      `;
    }).join("");
  }

  function drawTrajectories(ct) {
    if (!window.playbackTrajectories) return;
    const ctx = canvasTraj.getContext("2d");
    
    // Match canvas internal resolution to video's actual resolution
    if (vidAi.videoWidth > 0 && canvasTraj.width !== vidAi.videoWidth) {
      canvasTraj.width = vidAi.videoWidth;
      canvasTraj.height = vidAi.videoHeight;
    }
    ctx.clearRect(0, 0, canvasTraj.width, canvasTraj.height);

    const w = canvasTraj.width;
    const h = canvasTraj.height;
    if (w === 0 || h === 0) return;
    
    const fps = 30; // approx
    const currentFrame = Math.floor(ct * fps);

    // Helper to draw a single segment up to the current frame
    const drawSegment = (seg, color) => {
      ctx.beginPath();
      let started = false;
      for (const pt of seg.points_smoothed) {
         if (pt.frame_id > currentFrame) break;
         const x = pt.x * w;
         const y = pt.y * h;
         if (!started) {
            ctx.moveTo(x, y);
            started = true;
         } else {
            ctx.lineTo(x, y);
         }
      }
      if (started) {
         ctx.strokeStyle = color;
         ctx.lineWidth = 3;
         ctx.lineJoin = "round";
         ctx.lineCap = "round";
         ctx.stroke();
      }
    };

    const trajData = window.playbackTrajectories;
    
    // Draw hands
    if (trajData.hands) {
      if (trajData.hands.left && trajData.hands.left.segments) {
         trajData.hands.left.segments.forEach(seg => drawSegment(seg, "rgba(255, 102, 102, 0.8)"));
      }
      if (trajData.hands.right && trajData.hands.right.segments) {
         trajData.hands.right.segments.forEach(seg => drawSegment(seg, "rgba(51, 153, 255, 0.8)"));
      }
    }
    
    // Draw objects
    if (trajData.objects) {
      const objColors = ["rgba(0, 230, 118, 0.8)", "rgba(255, 204, 0, 0.8)", "rgba(176, 38, 255, 0.8)", "rgba(0, 229, 255, 0.8)"];
      let colorIdx = 0;
      for (const cls in trajData.objects) {
         const color = objColors[colorIdx % objColors.length];
         colorIdx++;
         const objData = trajData.objects[cls];
         if (objData && objData.segments) {
            objData.segments.forEach(seg => drawSegment(seg, color));
         }
      }
    }
  }

  socket.on("live_annotation", d => {
    if (annLiveDot) annLiveDot.classList.add("active");
    const stamp = formatVideoStamp(d.timestamp_ms, d.frame_id);
    const extra = d.extra || {};
    const annType = extra.annotation_type || d.module || "";

    let badgeClass = "system";
    let badgeLabel = d.module || "LIVE";
    let descHtml = d.message || "";

    if (annType === "hand_detection" || d.module === "Hand Tracker") {
      badgeClass = "hand";
      badgeLabel = "HAND";
      const hand = (extra.hand || "").toUpperCase();
      const conf = extra.confidence ? (extra.confidence * 100).toFixed(0) + "%" : "";
      descHtml = `<strong>${hand}</strong> hand detected` + (conf ? `<span class="ann-conf">Conf: ${conf}</span>` : "");
    } else if (annType === "interaction" || d.module === "Interaction Analyzer") {
      badgeClass = "interact";
      badgeLabel = "INTERACT";
      const hand = (extra.hand || "").toUpperCase();
      const obj = extra.object || "?";
      const intType = extra.interaction || "near";
      const conf = extra.confidence ? (extra.confidence * 100).toFixed(0) + "%" : "";
      descHtml = `<strong>${hand}</strong> hand ${intType} <strong>${obj}</strong>` + (conf ? `<span class="ann-conf">Conf: ${conf}</span>` : "");
    } else if (annType === "activity" || d.module === "Task Recognizer") {
      badgeClass = "activity";
      badgeLabel = "ACTIVITY";
      const action = extra.action || d.message || "";
      const conf = extra.confidence ? (extra.confidence * 100).toFixed(0) + "%" : "";
      descHtml = `<strong>${action}</strong>` + (conf ? `<span class="ann-conf">Conf: ${conf}</span>` : "");
    } else if (annType === "object_detection" || d.module === "Object Detector") {
      badgeClass = "object";
      badgeLabel = "OBJECT";
      const obj = extra.object || d.message || "?";
      const conf = extra.confidence ? (extra.confidence * 100).toFixed(0) + "%" : "";
      descHtml = `Object detected: <strong>${obj}</strong>` + (conf ? `<span class="ann-conf">Conf: ${conf}</span>` : "");
    } else if (annType === "semantic" || d.module === "Semantic Action Engine" || d.module === "Semantic Action") {
      badgeClass = "action";
      badgeLabel = "ACTION";
      const action = extra.action || d.message || "";
      const conf = extra.confidence ? (extra.confidence * 100).toFixed(0) + "%" : "";
      descHtml = `<strong style="color: var(--cyan)">${action}</strong>` + (conf ? `<span class="ann-conf">Conf: ${conf}</span>` : "");
    }

    addAnnotation(stamp, badgeClass, badgeLabel, descHtml);
    tlCurrent.textContent = d.message;
  });

  socket.on("live_metric", d => {
    if (!d || !d.metric_type || !d.values) return;
    const v = d.values;
    if (d.metric_type === "hands") {
      document.getElementById("sv-hands").innerHTML = `L: ${v.left_detected ? "yes" : "no"} | R: ${v.right_detected ? "yes" : "no"}<br><span style="font-size:0.65em; font-weight:normal; color:#aaa;">Hands: ${v.hand_count ?? 0}</span>`;
    } else if (d.metric_type === "objects") {
      const topObjs = (v.top_objects || []).join(", ");
      document.getElementById("sv-objects").innerHTML = `${v.unique_count ?? 0} unique<br><span style="font-size:0.65em; font-weight:normal; color:#aaa;">${topObjs || "none"}</span>`;
      document.getElementById("ss-objects").innerText = v.unique_count ?? 0;
      if (v.active_objects) {
        v.active_objects.forEach(o => {
           const existing = liveCumulativeObjs.get(o.name);
           if (!existing || o.conf > existing.conf) liveCumulativeObjs.set(o.name, o);
        });
        renderActiveObjects(Array.from(liveCumulativeObjs.values()));
      }
    } else if (d.metric_type === "interactions") {
      document.getElementById("sv-interactions").innerHTML = `${v.interaction_count ?? 0} total<br><span style="font-size:0.65em; font-weight:normal; color:#aaa;">${v.primary_interaction || "none"}</span>`;
      if (v.active_interactions) {
        v.active_interactions.forEach(ix => {
           const key = ix.hand + "_" + ix.action + "_" + ix.object;
           const existing = liveCumulativeInts.get(key);
           if (!existing || ix.conf > existing.conf) liveCumulativeInts.set(key, ix);
        });
        renderActiveInteractions(Array.from(liveCumulativeInts.values()));
      }
    } else if (d.metric_type === "depth") {
      const mean = v.mean_depth !== undefined ? Number(v.mean_depth).toFixed(3) : "0.000";
      tlCurrent.textContent = `Depth mean: ${mean}`;
      
      if (dmAvg) dmAvg.textContent = mean;
      if (dmScene) {
        if (Number(mean) > 0.6) dmScene.textContent = "FAR";
        else if (Number(mean) < 0.4) dmScene.textContent = "NEAR";
        else dmScene.textContent = "MID";
      }
    } else if (d.metric_type === "activity") {
      const task = (v.primary_task || v.dominant_activity || "NONE").toString();
      const conf = v.task_confidence !== undefined ? Math.round(v.task_confidence * 100) : 0;
      document.getElementById("sv-activity").innerHTML = `${task.toUpperCase()}<br><span style="font-size:0.65em; font-weight:normal; color:#aaa;">Conf: ${conf}%</span>`;
      document.getElementById("ss-task").innerText = `${task} (${conf}%)`;
    } else if (d.metric_type === "motion") {
      const hand = (v.hand || "").toLowerCase();
      const speedText = `${Number(v.mean_speed || 0).toFixed(2)} m/s`;
      if (hand === "left") {
        document.getElementById("av-vel-l").innerText = speedText;
      } else if (hand === "right") {
        document.getElementById("av-vel-r").innerText = speedText;
      }
    } else if (d.metric_type === "imu") {
      updateIMUCharts(v);
    }
  });

  socket.on("module_status", d => {
    const key = "m-" + d.module.replace(/ /g, "_");
    const li  = document.getElementById(key);
    if (!li) return;

    if (d.status === "running") {
      li.className = "running";
    } else if (d.status === "completed") {
      li.className = "completed";
      doneCount++;
      updateProgress();
    } else if (d.status === "failed") {
      li.className = "failed";
    }
  });

  socket.on("live_frame", d => {
    if (!d || !d.image) return;
    
    if (d.module === "Interaction Analyzer" || d.module === "Visualizer") {
      phAi.classList.add("hidden");
      if (imgAi) {
        imgAi.src = d.image;
        imgAi.classList.remove("hidden");
      }
      vidAi.classList.add("hidden");
      badgeLive.style.display = "inline";
      if (d.caption) {
        tlCurrent.textContent = d.caption;
      }
    } else if (d.module === "Depth Estimator") {
      phDepth.classList.add("hidden");
      if (vidDepthLive) {
        vidDepthLive.src = d.image;
        vidDepthLive.classList.remove("hidden");
      }
      vidDepth.classList.add("hidden");
      depthLive.style.display = "inline";
      depthMetrics.classList.remove("hidden");
    }
  });

  socket.on("pipeline_complete", d => {
    running = false;
    currentSessionName = d.session_name || currentSessionName;
    btnStart.disabled = false;
    btnStop.disabled  = true;
    setStatus("Complete", "dot-success");
    updateProgress();
    log("Pipeline finished! Loading annotated AI video…", "success");

    const annotatedSrc = d.visualization_path || ("/output/" + d.session_name + "/visualization.mp4");
    vidAi.onloadeddata = () => {
      phAi.classList.add("hidden");
      if (imgAi) imgAi.classList.add("hidden");
      vidAi.classList.remove("hidden");
      badgeLive.style.display = "inline";
    };
    vidAi.onerror = () => {
      log("Annotated video could not load, keeping the latest live annotated frame visible.", "warning");
      vidAi.classList.add("hidden");
      if (imgAi && imgAi.src) {
        imgAi.classList.remove("hidden");
        phAi.classList.add("hidden");
      } else {
        phAi.classList.remove("hidden");
      }
    };
    vidAi.src = annotatedSrc;
    vidAi.load();

    const depthSrc = "/output/" + d.session_name + "/depth.mp4";
    vidDepth.onerror = () => {
      // Depth might not exist in fast mode
      vidDepth.classList.add("hidden");
    };
    vidDepth.onloadeddata = () => {
      phDepth.classList.add("hidden");
      if (vidDepthLive) vidDepthLive.classList.add("hidden");
      vidDepth.classList.remove("hidden");
      depthLive.style.display = "inline";
    };
    vidDepth.src = depthSrc;
    vidDepth.load();

    const btnDownload = document.getElementById("btn-download-dataset");
    if (btnDownload) {
        btnDownload.href = "/output/" + d.session_name + "/combined_dataset.csv";
        btnDownload.classList.remove("hidden");
    }

    populateDashboard(d.session_name);
  });

  // ── File upload ────────────────────────────────────────────────────────
  uploadZone.addEventListener("click", () => videoInput.click());
  uploadZone.addEventListener("dragover", e => { e.preventDefault(); uploadZone.classList.add("drag"); });
  uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag"));
  uploadZone.addEventListener("drop", e => {
    e.preventDefault(); uploadZone.classList.remove("drag");
    if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
  });
  videoInput.addEventListener("change", e => {
    if (e.target.files.length) handleFile(e.target.files[0]);
  });

  clearFile.addEventListener("click", () => {
    videoInput.value = "";
    videoPath = null;
    uploadZone.classList.remove("hidden");
    fileChip.classList.add("hidden");
    phOrig.classList.remove("hidden");
    vidOrig.classList.add("hidden");
    vidOrig.src = "";
    phAi.classList.remove("hidden");
    if (imgAi) {
      imgAi.classList.add("hidden");
      imgAi.src = "";
    }
    vidAi.classList.add("hidden");
    vidAi.src = "";
    badgeLive.style.display = "none";
    progressFill.style.width = "0%";
    tlFill.style.width = "0%";
    tlPct.textContent = "0%";
    progressLabel.textContent = "Idle";
    doneCount = 0;
    currentSessionName = null;
    resetModules();
    const btnDownload = document.getElementById("btn-download-dataset");
    if (btnDownload) btnDownload.classList.add("hidden");
    stopWebcamPreview();
  });

  btnExport.addEventListener("click", () => {
    if (!currentSessionName) {
      log("Run an analysis first, then export the session files.", "warning");
      return;
    }
    window.location.href = `/download_export/${encodeURIComponent(currentSessionName)}`;
    log("Export started for session: " + currentSessionName, "success");
  });

  function handleFile(file) {
    if (!file.type.startsWith("video/")) { log("Invalid file — select a video.", "error"); return; }
    log("Uploading " + file.name + "…", "info");

    const fd = new FormData();
    fd.append("video", file);

    fetch("/upload", { method: "POST", body: fd })
      .then(r => r.json())
      .then(d => {
        if (d.success) {
          stopWebcamPreview();
          videoPath = d.filepath;
          fileName.textContent = d.filename;
          uploadZone.classList.add("hidden");
          fileChip.classList.remove("hidden");
          log("Upload OK: " + d.filename, "success");

          // Show original video via local object URL
          vidOrig.src = URL.createObjectURL(file);
          phOrig.classList.add("hidden");
          vidOrig.classList.remove("hidden");
        } else {
          log("Upload failed: " + d.error, "error");
        }
      })
      .catch(e => log("Upload error: " + e, "error"));
  }

  // ── Controls ───────────────────────────────────────────────────────────
  btnWebcam.addEventListener("click", async () => {
    try {
      if (webcamStream) {
        stopWebcamPreview();
        log("Webcam preview stopped.", "warning");
        setStatus("Ready", "dot-idle");
        return;
      }
      await startWebcamPreview();
    } catch (e) {
      log("Webcam unavailable: " + e.message, "error");
      setStatus("Error", "dot-error");
    }
  });

  btnStart.addEventListener("click", async () => {
    if (!videoPath && !webcamMode) { log("Upload a video first.", "warning"); return; }
    if (running) return;

    running = true;
    doneCount = 0;
    resetModules();
    updateProgress();
    btnStart.disabled = true;
    btnStop.disabled  = false;
    setStatus("Processing…", "dot-running");

    // Reset AI video panel
    phAi.classList.remove("hidden");
    if (imgAi) {
      imgAi.classList.add("hidden");
      imgAi.src = "";
    }
    vidAi.classList.add("hidden");
    badgeLive.style.display = "none";
    currentTaskBadge.style.display = "none";

    try {
      if (webcamMode && !videoPath) {
        log("Capturing webcam clip for analysis...", "info");
        const clip = await captureWebcamClip(5000);
        const ext = (clip.type || "").includes("mp4") ? "mp4" : "webm";
        const webcamFile = new File([clip], `webcam_capture_${Date.now()}.${ext}`, { type: clip.type || "video/webm" });
        const fd = new FormData();
        fd.append("video", webcamFile);
        const uploadRes = await fetch("/upload", { method: "POST", body: fd }).then(r => r.json());
        if (!uploadRes.success) throw new Error(uploadRes.error || "Webcam upload failed.");
        videoPath = uploadRes.filepath;
        log("Webcam clip uploaded: " + uploadRes.filename, "success");
      }

      const skeletonOnly = document.getElementById("chk-skeleton-only").checked;
      const startRes = await fetch("/start_pipeline", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({ video_path: videoPath, skeleton_only: skeletonOnly })
      }).then(r => r.json());
      if (startRes.error) {
        log("Start failed: " + startRes.error, "error");
        running = false;
        btnStart.disabled = false;
        btnStop.disabled  = true;
        setStatus("Error", "dot-error");
      }
    } catch (e) {
      log("Fetch error: " + e, "error");
      running = false;
      btnStart.disabled = false;
      btnStop.disabled  = true;
      setStatus("Error", "dot-error");
    }
  });

  btnStop.addEventListener("click", () => {
    if (!running) return;
    fetch("/stop_pipeline", {method:"POST"}).then(() => {
      log("Stop signal sent.", "warning");
      btnStop.disabled = true;
    });
  });

  document.getElementById("btn-clear-log").addEventListener("click", () => {
    logBody.innerHTML = "";
  });

  async function populateDashboard(session_name) {
    const basePath = `/output/${session_name}/`;

    try {
      const [handsRes, objectsRes, interactionsRes, actionsRes, semanticRes, imuRes, motionStatsRes, trajRes] = await Promise.all([
        fetch(basePath + "hand_keypoints_2d.json").then(r => r.json()).catch(() => null),
        fetch(basePath + "object_annotations.json").then(r => r.json()).catch(() => null),
        fetch(basePath + "hand_object_interactions.json").then(r => r.json()).catch(() => null),
        fetch(basePath + "actions.json").then(r => r.json()).catch(() => null),
        fetch(basePath + "semantic_actions.json").then(r => r.json()).catch(() => null),
        fetch(basePath + "pseudo_imu.json").then(r => r.json()).catch(() => null),
        fetch(basePath + "motion_statistics.json").then(r => r.json()).catch(() => null),
        fetch(basePath + "trajectories.json").then(r => r.json()).catch(() => null)
      ]);

      // 1. Hand Tracking
      if (handsRes && handsRes.frames) {
        let leftFrames = 0;
        let rightFrames = 0;
        handsRes.frames.forEach(f => {
          if (f.hands) {
             let hasL = false, hasR = false;
             f.hands.forEach(h => {
               if (h.hand_id === "left") hasL = true;
               if (h.hand_id === "right") hasR = true;
             });
             if (hasL) leftFrames++;
             if (hasR) rightFrames++;
          }
        });
        const totalFrames = Math.max(handsRes.frames.length, 1);
        const lPct = Math.round((leftFrames / totalFrames) * 100);
        const rPct = Math.round((rightFrames / totalFrames) * 100);
        document.getElementById("sv-hands").innerHTML = `L: ${lPct}% | R: ${rPct}%`;
      }

      // 2. Objects Detected
      if (objectsRes && objectsRes.summary) {
        const uniqueCount = objectsRes.summary.unique_classes_detected ? objectsRes.summary.unique_classes_detected.length : 0;
        const topObjs = objectsRes.summary.unique_classes_detected ? objectsRes.summary.unique_classes_detected.slice(0, 2).join(', ') : '';
        document.getElementById("sv-objects").innerHTML = `${uniqueCount} unique<br><span style="font-size:0.65em; font-weight:normal; color:#aaa;">${topObjs}</span>`;
        document.getElementById("ss-objects").innerText = uniqueCount;
      } else if (objectsRes && objectsRes.frames) {
        let uniqueObjs = new Set();
        objectsRes.frames.forEach(f => {
            if (f.objects) f.objects.forEach(o => uniqueObjs.add(o.class_name));
        });
        const arr = Array.from(uniqueObjs);
        const topObjs = arr.slice(0, 2).join(', ');
        document.getElementById("sv-objects").innerHTML = `${arr.length} unique<br><span style="font-size:0.65em; font-weight:normal; color:#aaa;">${topObjs}</span>`;
        document.getElementById("ss-objects").innerText = arr.length;
      }

      // 3. Interactions
      if (interactionsRes && interactionsRes.frames) {
        let intCount = 0;
        let types = new Set();
        interactionsRes.frames.forEach(f => {
           if (f.interactions) {
             f.interactions.forEach(i => {
                if (i.interaction_type && i.interaction_type !== "none" && i.interaction_type !== "no_object_detected") {
                   intCount++;
                   types.add(i.interaction_type);
                }
             });
           }
        });
        const topTypes = Array.from(types).slice(0, 2).join(', ') || "None";
        document.getElementById("sv-interactions").innerHTML = `${intCount} total<br><span style="font-size:0.65em; font-weight:normal; color:#aaa;">${topTypes}</span>`;
      }

      // 4. Current Activity
      if (actionsRes && actionsRes.frames) {
        let allActs = new Set();
        let lastAction = "IDLE";
        let lastConf = 0;
        
        actionsRes.frames.forEach(f => {
           if (f.smoothed_activity) {
              allActs.add(f.smoothed_activity);
              if (f.smoothed_activity !== "idle" || lastAction === "IDLE") {
                 lastAction = f.smoothed_activity;
                 lastConf = f.confidence !== undefined ? f.confidence : 1.0;
              }
           }
        });
        document.getElementById("sv-activity").innerHTML = `${lastAction.toUpperCase()}<br><span style="font-size:0.65em; font-weight:normal; color:#aaa;">Conf: ${(lastConf*100).toFixed(0)}%</span>`;
        document.getElementById("ss-actions").innerText = allActs.size;
        document.getElementById("ss-frames").innerText = actionsRes.frames.length;
      }

      // 4a. Semantic Actions
      if (semanticRes && semanticRes.events && semanticRes.events.length > 0) {
        const lastEv = semanticRes.events[semanticRes.events.length - 1];
        document.getElementById("sv-semantic").innerHTML = `${lastEv.action}<br><span style="font-size:0.65em; font-weight:normal; color:#aaa;">Conf: ${(lastEv.confidence*100).toFixed(0)}%</span>`;
      }

      // 4b. Task summary
      try {
        const taskSummary = await fetch(basePath + "task_summary.json").then(r => r.json()).catch(() => null);
        if (taskSummary && taskSummary.primary_task) {
          document.getElementById("ss-task").innerText = `${taskSummary.primary_task} (${Math.round((taskSummary.task_confidence || 0) * 100)}%)`;
        }
      } catch (e) {
        console.warn("Task summary load failed", e);
      }

      // 5. Populate Event Log Timeline
      try {
        const metadataRes = await fetch(basePath + "metadata.json").then(r => r.json()).catch(() => null);
        const fps = metadataRes ? (metadataRes.fps || 30) : 30;
        const logBody = document.getElementById("log-body");
        
        const fmtTime = (fid) => {
           const t = fid / fps;
           const h = 12 + Math.floor(t / 3600);
           const m = Math.floor((t % 3600) / 60);
           const s = t % 60;
           return `${h.toString().padStart(2, '0')}:${m.toString().padStart(2, '0')}:${s.toFixed(3).padStart(6, '0')}`;
        };

        const totalFrames = Math.max(handsRes?.frames?.length || 0, objectsRes?.frames?.length || 0, actionsRes?.frames?.length || 0);
        let logEvents = [];
        let playbackActiveObjects = new Array(totalFrames).fill([]);
        let playbackActiveInteractions = new Array(totalFrames).fill([]);
        
        let playbackIMU = new Array(totalFrames).fill(null);
        if (imuRes && motionStatsRes && imuRes.hands && motionStatsRes.hands) {
            const hid = imuRes.hands["right"] ? "right" : (imuRes.hands["left"] ? "left" : null);
            if (hid) {
                const hImu = imuRes.hands[hid];
                const hStats = motionStatsRes.hands[hid];
                for (let i = 0; i < totalFrames; i++) {
                    const v_x = (hStats.velocity[i] && hStats.velocity[i].x) || 0.0;
                    const v_y = (hStats.velocity[i] && hStats.velocity[i].y) || 0.0;
                    const a_x = hImu.pseudo_accel_x[i] || 0.0;
                    const a_y = hImu.pseudo_accel_y[i] || 0.0;
                    const a_mag = hImu.pseudo_accel_magnitude[i] || 0.0;
                    const jerk = hImu.pseudo_jerk[i] || 0.0;
                    const energy = (v_x*v_x + v_y*v_y) * 0.5;
                    playbackIMU[i] = { acc_x: a_x, acc_y: a_y, acc_mag: a_mag, vel_x: v_x, vel_y: v_y, jerk: jerk, energy: energy };
                }
            }
        }
        
        let prevObjs = new Set();
        let prevHands = new Set();
        let prevInteraction = "none";

        let playbackTasks = new Array(totalFrames).fill(null);
        if (actionsRes && actionsRes.frames) {
            actionsRes.frames.forEach(f => {
                if (f.frame_id >= 0 && f.frame_id < totalFrames) {
                    playbackTasks[f.frame_id] = f.current_task || null;
                }
            });
        }
        
        let prevActivity = "idle";

        const chunkSize = 250;
        for (let start = 0; start < totalFrames; start += chunkSize) {
           const end = Math.min(totalFrames, start + chunkSize);
           for (let i = start; i < end; i++) {
              const timeStr = fmtTime(i);
           
              // Hands
              if (handsRes && handsRes.frames && handsRes.frames[i]) {
                 let currHands = new Set();
                 if (handsRes.frames[i].hands) {
                     handsRes.frames[i].hands.forEach(h => currHands.add(h.hand_id));
                 }
                 currHands.forEach(h => {
                    if (!prevHands.has(h)) logEvents.push({ timeSec: i/fps, timeStr: timeStr, msg: `Hand Detected: ${h.toUpperCase()}`, level: 'info' });
                 });
                 prevHands.forEach(h => {
                    if (!currHands.has(h)) logEvents.push({ timeSec: i/fps, timeStr: timeStr, msg: `Hand Lost: ${h.toUpperCase()}`, level: 'info' });
                 });
                 prevHands = currHands;
              }

              // Objects
              if (objectsRes && objectsRes.frames && objectsRes.frames[i]) {
                 let currObjs = new Map();
                 let aoList = [];
                 if (objectsRes.frames[i].objects) {
                     objectsRes.frames[i].objects.forEach(o => {
                         let c = currObjs.get(o.class_name) || 0;
                         if (o.confidence > c) {
                           currObjs.set(o.class_name, o.confidence);
                         }
                     });
                     currObjs.forEach((conf, name) => aoList.push({name, conf}));
                 }
                 playbackActiveObjects[i] = aoList;
                 
                 currObjs.forEach((conf, obj) => {
                    if (!prevObjs.has(obj)) logEvents.push({ timeSec: i/fps, timeStr: timeStr, msg: `Object Detected: ${obj} (Conf: ${(conf*100).toFixed(0)}%)`, level: 'success' });
                 });
                 prevObjs = new Set(currObjs.keys());
              } else {
                 playbackActiveObjects[i] = [];
              }

              // Interactions
              if (interactionsRes && interactionsRes.frames && interactionsRes.frames[i]) {
                  let currInt = "none";
                  let aiList = [];
                  const frameInteractions = interactionsRes.frames[i].interactions || [];
                  const primaryInteraction = interactionsRes.frames[i].primary_interaction
                    || frameInteractions.find(ix => ix.interaction_type && ix.interaction_type !== "none" && ix.interaction_type !== "no_object_detected");
                  if (primaryInteraction) {
                      currInt = primaryInteraction.interaction_type || "none";
                  }
                  
                  frameInteractions.forEach(ix => {
                      if (ix.interaction_type && ix.interaction_type !== "none" && ix.interaction_type !== "no_object_detected") {
                          aiList.push({
                              hand: (ix.hand_id || "unknown").toUpperCase(),
                              action: ix.interaction_type,
                              object: ix.object_class || "unknown",
                              conf: ix.confidence || 0
                          });
                      }
                  });
                  playbackActiveInteractions[i] = aiList;
                  
                  if (currInt !== prevInteraction && currInt !== "none" && currInt !== "no_object_detected") {
                      logEvents.push({ timeSec: i/fps, timeStr: timeStr, msg: `Interaction: ${currInt}`, level: 'warning' });
                  }
                  prevInteraction = currInt;
              } else {
                  playbackActiveInteractions[i] = [];
              }

              // Activities
              if (actionsRes && actionsRes.frames && actionsRes.frames[i]) {
                  let currAct = actionsRes.frames[i].smoothed_activity || "idle";
                  let conf = actionsRes.frames[i].confidence || 1.0;
                  if (currAct !== prevActivity) {
                      if (currAct !== "idle") {
                          logEvents.push({ timeSec: i/fps, timeStr: timeStr, msg: `Activity: ${currAct.toUpperCase()} (Conf: ${(conf*100).toFixed(0)}%)`, level: 'error' });
                      }
                      prevActivity = currAct;
                  }
              }

              // Semantic Actions
              if (semanticRes && semanticRes.events) {
                 const evs = semanticRes.events.filter(e => e.frame_id === i);
                 evs.forEach(ev => {
                    logEvents.push({ timeSec: i/fps, timeStr: timeStr, msg: ev.action, level: 'semantic', conf: ev.confidence });
                 });
              }
           }
           await new Promise(resolve => requestAnimationFrame(resolve));
        }

        // Process badges and css classes
        logEvents = logEvents.map(ev => {
           let badgeClass = "system";
           let badgeLabel = "INFO";
           let descHtml = ev.msg;
           if (ev.level === "success") { badgeClass = "object"; badgeLabel = "OBJECT"; }
           if (ev.level === "warning") { badgeClass = "interact"; badgeLabel = "INTERACT"; }
           if (ev.level === "error") { badgeClass = "activity"; badgeLabel = "ACTIVITY"; }
           if (ev.level === "info") { badgeClass = "hand"; badgeLabel = "HAND"; }
           if (ev.level === "semantic") { badgeClass = "action"; badgeLabel = "ACTION"; }
           
           // Format desc strings visually if possible
           if (badgeClass === "hand" && descHtml.includes("Hand Detected:")) {
             descHtml = `<strong>${descHtml.replace("Hand Detected: ", "")}</strong> hand detected`;
           } else if (badgeClass === "hand" && descHtml.includes("Hand Lost:")) {
             descHtml = `<strong>${descHtml.replace("Hand Lost: ", "")}</strong> hand lost`;
           } else if (badgeClass === "object" && descHtml.includes("Object Detected:")) {
             const parts = descHtml.replace("Object Detected: ", "").split(" (Conf: ");
             descHtml = `Object detected: <strong>${parts[0]}</strong>` + (parts[1] ? `<span class="ann-conf">Conf: ${parts[1].replace(")","")}</span>` : "");
           } else if (badgeClass === "interact" && descHtml.includes("Interaction:")) {
             descHtml = `Interaction: <strong>${descHtml.replace("Interaction: ", "")}</strong>`;
           } else if (badgeClass === "activity" && descHtml.includes("Activity:")) {
             const parts = descHtml.replace("Activity: ", "").split(" (Conf: ");
             descHtml = `<strong>${parts[0]}</strong>` + (parts[1] ? `<span class="ann-conf">Conf: ${parts[1].replace(")","")}</span>` : "");
           } else if (badgeClass === "action") {
             descHtml = `<strong style="color: var(--cyan)">${descHtml}</strong>` + (ev.conf ? `<span class="ann-conf">Conf: ${(ev.conf*100).toFixed(0)}%</span>` : "");
           }
           
           return { ...ev, badgeClass, badgeLabel, descHtml };
        });

        // Sync with Video Playback
        window.currentLogEvents = logEvents;
        
        // Mark all current events as shown so they don't duplicate during playback
        window.shownLogEvents = new Set(logEvents.map((_, i) => i));
        
        window.playbackActiveObjects = playbackActiveObjects;
        window.playbackActiveInteractions = playbackActiveInteractions;
        
        let cumulativeObjs = [];
        let cumulativeInts = [];
        const accObjs = new Map();
        const accInts = new Map();
        
        for (let i = 0; i < totalFrames; i++) {
            if (playbackActiveObjects[i]) {
                playbackActiveObjects[i].forEach(o => {
                    const existing = accObjs.get(o.name);
                    if (!existing || o.conf > existing.conf) {
                        accObjs.set(o.name, { ...o });
                    }
                });
            }
            if (playbackActiveInteractions[i]) {
                playbackActiveInteractions[i].forEach(ix => {
                    const key = ix.hand + "_" + ix.action + "_" + ix.object;
                    const existing = accInts.get(key);
                    if (!existing || ix.conf > existing.conf) {
                        accInts.set(key, { ...ix });
                    }
                });
            }
            cumulativeObjs[i] = Array.from(accObjs.values());
            cumulativeInts[i] = Array.from(accInts.values());
        }
        
        window.playbackCumulativeObjects = cumulativeObjs;
        window.playbackCumulativeInteractions = cumulativeInts;
        
        window.playbackIMU = playbackIMU;
        window.playbackTrajectories = trajRes;
        window.playbackTasks = playbackTasks;
        // Do not clear logBody so live annotations persist until user clears them manually
        
        currentTaskBadge.style.display = "inline-block";
        
        btnToggleTraj.classList.remove("hidden");
        btnToggleTraj.onclick = () => {
          showTrajectories = !showTrajectories;
          btnToggleTraj.innerText = showTrajectories ? "Trajectories: ON" : "Trajectories: OFF";
          btnToggleTraj.style.background = showTrajectories ? "rgba(0, 230, 118, 0.2)" : "rgba(255,255,255,0.05)";
          if (!showTrajectories) {
            const ctx = canvasTraj.getContext("2d");
            ctx.clearRect(0, 0, canvasTraj.width, canvasTraj.height);
          } else {
            drawTrajectories(vidAi.currentTime);
          }
        };
        
        if (!aiTimelineBound) {
          aiTimelineBound = true;
          
          let activeVideo = null;
          let playbackLoopId = null;
          let isSyncing = false;
          let isPlaySyncing = false;
          let isPauseSyncing = false;
          
          function handleTimeUpdate(ct) {
             const d  = (activeVideo && activeVideo.duration) ? activeVideo.duration : (vidAi.duration || 1);
             const pct = Math.min(1.0, Math.max(0.0, ct / d));
             tlFill.style.width = (pct * 100) + "%";
             tlPct.textContent = Math.round(pct * 100) + "%";
             
             const totalFrames = window.playbackIMU ? window.playbackIMU.length : 1;
             const fIdx = Math.min(totalFrames - 1, Math.floor(pct * totalFrames));
             const virtualTimeSec = fIdx / fps;
             
             if (showTrajectories) {
                 drawTrajectories(virtualTimeSec);
             }
             
             let added = false;
             window.currentLogEvents.forEach((ev, idx) => {
                if (ev.timeSec <= virtualTimeSec && !window.shownLogEvents.has(idx)) {
                   window.shownLogEvents.add(idx);
                   const el = document.createElement("div");
                   el.className = `ann-entry ann-${ev.badgeClass} current-run`;
                   el.innerHTML = `
                     <span class="ann-time">[${ev.timeStr}]</span> 
                     <span class="ann-badge ${ev.badgeClass}">${ev.badgeLabel}</span> 
                     <span class="ann-desc">${ev.descHtml}</span>
                   `;
                   logBody.appendChild(el);
                   added = true;
                }
             });
             if (added) {
                logBody.scrollTop = logBody.scrollHeight;
             }
             
             // Update IMU and Tasks ONLY (Action and Interactions remain completely stable)
             if (fIdx >= 0 && fIdx < window.playbackIMU.length) {
                 const imu = window.playbackIMU[fIdx];
                 if (imu) {
                     const startIndex = Math.max(0, fIdx - maxChartPoints);
                     const historicalIMU = window.playbackIMU.slice(startIndex, fIdx + 1);
                     updateIMUCharts(historicalIMU, true);
                 }
                 
                 const task = window.playbackTasks[fIdx];
                 if (task && task !== "Idle / No dominant task") {
                     currentTaskBadge.innerHTML = `Current Task: ${task}`;
                     currentTaskBadge.style.display = "inline-block";
                 } else {
                     currentTaskBadge.style.display = "none";
                 }
             }
          }
          
          function startPlaybackLoop(sourceVideo) {
              activeVideo = sourceVideo;
              if (playbackLoopId) cancelAnimationFrame(playbackLoopId);
              
              function loop() {
                  if (activeVideo && !activeVideo.paused && !activeVideo.ended) {
                      handleTimeUpdate(activeVideo.currentTime);
                      playbackLoopId = requestAnimationFrame(loop);
                  }
              }
              loop();
          }

          function rebuildLogsForSeek() {
             document.querySelectorAll(".ann-entry.current-run").forEach(e => e.remove());
             window.shownLogEvents.clear();
          }

          // --- ORG VIDEO ---
          if (vidOrig) {
             vidOrig.addEventListener("play", () => {
                 if (isPlaySyncing) return;
                 isPlaySyncing = true;
                 if (vidOrig.currentTime === 0) rebuildLogsForSeek();
                 if (vidDepth && vidDepth.paused) vidDepth.play();
                 if (vidAi && vidAi.paused) vidAi.play();
                 startPlaybackLoop(vidOrig);
                 setTimeout(() => isPlaySyncing = false, 50);
             });
             vidOrig.addEventListener("pause", () => {
                 if (isPauseSyncing || vidOrig.ended) return;
                 isPauseSyncing = true;
                 if (vidDepth && !vidDepth.paused) vidDepth.pause();
                 if (vidAi && !vidAi.paused) vidAi.pause();
                 setTimeout(() => isPauseSyncing = false, 50);
             });
             vidOrig.addEventListener("seeked", () => {
                 if (isSyncing) return;
                 if (vidOrig.paused && !vidOrig.played.length && vidOrig.currentTime === 0) return;
                 isSyncing = true;
                 if (vidDepth) vidDepth.currentTime = vidOrig.currentTime;
                 if (vidAi) vidAi.currentTime = vidOrig.currentTime;
                 activeVideo = vidOrig;
                 rebuildLogsForSeek();
                 handleTimeUpdate(vidOrig.currentTime);
                 setTimeout(() => isSyncing = false, 50);
             });
          }

          // --- AI VIDEO ---
          if (vidAi) {
             vidAi.addEventListener("play", () => {
                 if (isPlaySyncing) return;
                 isPlaySyncing = true;
                 if (vidAi.currentTime === 0) rebuildLogsForSeek();
                 if (vidDepth && vidDepth.paused) vidDepth.play();
                 // Do NOT start org video
                 startPlaybackLoop(vidAi);
                 setTimeout(() => isPlaySyncing = false, 50);
             });
             vidAi.addEventListener("pause", () => {
                 if (isPauseSyncing || vidAi.ended) return;
                 isPauseSyncing = true;
                 if (vidDepth && !vidDepth.paused) vidDepth.pause();
                 setTimeout(() => isPauseSyncing = false, 50);
             });
             vidAi.addEventListener("seeked", () => {
                 if (isSyncing) return;
                 if (vidAi.paused && !vidAi.played.length && vidAi.currentTime === 0) return;
                 isSyncing = true;
                 if (vidDepth) vidDepth.currentTime = vidAi.currentTime;
                 // Do NOT seek org video
                 activeVideo = vidAi;
                 rebuildLogsForSeek();
                 handleTimeUpdate(vidAi.currentTime);
                 setTimeout(() => isSyncing = false, 50);
             });
          }

          // --- DEPTH VIDEO ---
          if (vidDepth) {
             vidDepth.addEventListener("play", () => {
                 if (isPlaySyncing) return;
                 isPlaySyncing = true;
                 if (vidDepth.currentTime === 0) rebuildLogsForSeek();
                 if (vidOrig && vidOrig.paused) vidOrig.play();
                 // Do NOT start AI video
                 startPlaybackLoop(vidDepth);
                 setTimeout(() => isPlaySyncing = false, 50);
             });
             vidDepth.addEventListener("pause", () => {
                 if (isPauseSyncing || vidDepth.ended) return;
                 isPauseSyncing = true;
                 if (vidOrig && !vidOrig.paused) vidOrig.pause();
                 setTimeout(() => isPauseSyncing = false, 50);
             });
             vidDepth.addEventListener("seeked", () => {
                 if (isSyncing) return;
                 if (vidDepth.paused && !vidDepth.played.length && vidDepth.currentTime === 0) return;
                 isSyncing = true;
                 if (vidOrig) vidOrig.currentTime = vidDepth.currentTime;
                 // Do NOT seek AI video
                 activeVideo = vidDepth;
                 rebuildLogsForSeek();
                 handleTimeUpdate(vidDepth.currentTime);
                 setTimeout(() => isSyncing = false, 50);
             });
          }
        }

        // Removed initial dispatch so the UI retains the final live state until user presses play
      } catch(e) {
        console.error("Error generating event log timeline:", e);
      }

    } catch (e) {
      console.error("Error populating dashboard:", e);
    }
  }
});
