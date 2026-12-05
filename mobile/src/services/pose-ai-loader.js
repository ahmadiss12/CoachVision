/**
 * Loads the on-device pose AI (MediaPipe) inside a WebView.
 *
 * The AI needs about 17 MB of files. They used to download from the
 * internet every time a live workout opened, which takes minutes on a slow
 * connection. Now each file is downloaded once, kept in the WebView's own
 * storage, and read from there afterwards, so later workouts start in about
 * a second and work offline.
 *
 * POSE_AI_LOADER_JS is plain JavaScript injected into the WebView pages. It
 * must not contain backticks or "${": it is embedded in String.raw templates.
 */

export const POSE_AI_VERSION = '0.10.35';

const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${POSE_AI_VERSION}`;

// Sizes are the real file sizes; they are only used to show progress.
export const POSE_AI_FILES = [
    { key: 'bundle', url: `${CDN}/vision_bundle.mjs`, type: 'text/javascript', size: 136993 },
    { key: 'loader', url: `${CDN}/wasm/vision_wasm_internal.js`, type: 'text/javascript', size: 322044 },
    { key: 'wasm', url: `${CDN}/wasm/vision_wasm_internal.wasm`, type: 'application/wasm', size: 11153617 },
    {
        key: 'model',
        url: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
        type: 'application/octet-stream',
        size: 5777746,
    },
];

// Every WebView that uses the AI loads its page with this base URL, so they
// share one origin and one copy of the saved files.
export const POSE_AI_BASE_URL = 'https://coachvision.local';

// A download that receives nothing for this long is treated as stalled.
const STALL_MS = 30000;

export const POSE_AI_LOADER_JS = `
(function () {
  var FILES = ${JSON.stringify(POSE_AI_FILES)};
  var CACHE_NAME = "coachvision-ai-${POSE_AI_VERSION}";
  var LOCK_NAME = "coachvision-ai-files";
  var STALL_MS = ${STALL_MS};
  var TOTAL = FILES.reduce(function (sum, f) { return sum + f.size; }, 0);
  var channel = null;
  try { channel = new BroadcastChannel("coachvision-ai"); } catch (e) { channel = null; }

  async function openCache() {
    try {
      return await caches.open(CACHE_NAME);
    } catch (e) {
      return null;
    }
  }

  async function download(file, onBytes) {
    var controller = new AbortController();
    var timer = null;
    function arm() {
      clearTimeout(timer);
      timer = setTimeout(function () { controller.abort(); }, STALL_MS);
    }
    arm();
    try {
      var res = await fetch(file.url, { signal: controller.signal });
      if (!res.ok) {
        throw new Error("Download failed (" + res.status + ")");
      }
      if (!res.body || !res.body.getReader) {
        var whole = new Uint8Array(await res.arrayBuffer());
        onBytes(whole.length);
        return whole;
      }
      var reader = res.body.getReader();
      var chunks = [];
      var received = 0;
      while (true) {
        var step = await reader.read();
        if (step.done) {
          break;
        }
        arm();
        chunks.push(step.value);
        received += step.value.length;
        onBytes(step.value.length);
      }
      var out = new Uint8Array(received);
      var offset = 0;
      for (var i = 0; i < chunks.length; i += 1) {
        out.set(chunks[i], offset);
        offset += chunks[i].length;
      }
      return out;
    } catch (error) {
      if (controller.signal.aborted) {
        var stalled = new Error("The AI download stopped.");
        stalled.code = "stalled";
        throw stalled;
      }
      var failed = new Error("Couldn't download the AI.");
      failed.code = "offline";
      throw failed;
    } finally {
      clearTimeout(timer);
    }
  }

  async function readOrDownload(onProgress) {
    var cache = await openCache();
    var files = {};
    var done = 0;
    for (var i = 0; i < FILES.length; i += 1) {
      var file = FILES[i];
      var hit = cache ? await cache.match(file.url) : null;
      if (hit) {
        files[file.key] = new Uint8Array(await hit.arrayBuffer());
        done += file.size;
        onProgress(done, TOTAL, false);
        continue;
      }
      var before = done;
      files[file.key] = await download(file, function (n) {
        done = Math.min(before + file.size, done + n);
        onProgress(done, TOTAL, true);
      });
      done = before + file.size;
      if (cache) {
        try {
          await cache.put(file.url, new Response(files[file.key], { headers: { "content-type": file.type } }));
        } catch (e) {
          // Storage full or unavailable: the AI still works this time.
        }
      }
    }
    return files;
  }

  // Resolves with the file bytes. If another page (the background download
  // on Workout setup) is already fetching them, waits for it and shows its
  // progress, so the files are not downloaded twice at once. If that page
  // goes quiet for STALL_MS (Android can pause a hidden page), stops waiting
  // and downloads the rest itself.
  function getFiles(onProgress) {
    function ownProgress(done, total, fromNetwork) {
      onProgress(done, total, fromNetwork);
      if (channel && fromNetwork) {
        channel.postMessage({ type: "progress", done: done, total: total });
      }
    }
    if (!(navigator.locks && navigator.locks.request)) {
      return readOrDownload(ownProgress);
    }
    var wait = new AbortController();
    var waitTimer = null;
    function armWait() {
      clearTimeout(waitTimer);
      waitTimer = setTimeout(function () { wait.abort(); }, STALL_MS);
    }
    function relay(event) {
      if (event.data && event.data.type === "progress") {
        armWait();
        onProgress(event.data.done, event.data.total, true);
      }
    }
    function stopWaiting() {
      clearTimeout(waitTimer);
      if (channel) {
        channel.removeEventListener("message", relay);
      }
    }
    if (channel) {
      channel.addEventListener("message", relay);
    }
    armWait();
    return navigator.locks.request(LOCK_NAME, { signal: wait.signal }, function () {
      stopWaiting();
      return readOrDownload(ownProgress);
    }).catch(function (error) {
      stopWaiting();
      if (error && error.name === "AbortError") {
        return readOrDownload(ownProgress);
      }
      throw error;
    });
  }

  async function clearFiles() {
    try {
      await caches.delete(CACHE_NAME);
    } catch (e) {
      // Nothing saved.
    }
  }

  function blobUrl(bytes, type) {
    return URL.createObjectURL(new Blob([bytes], { type: type }));
  }

  // Tries the preferred delegate first, then the other one.
  async function createLandmarker(files, preferred) {
    var vision = await import(blobUrl(files.bundle, "text/javascript"));
    var fileset = {
      wasmLoaderPath: blobUrl(files.loader, "text/javascript"),
      wasmBinaryPath: blobUrl(files.wasm, "application/wasm")
    };
    var order = preferred === "GPU" ? ["GPU", "CPU"] : ["CPU", "GPU"];
    var lastError = null;
    for (var i = 0; i < order.length; i += 1) {
      try {
        var landmarker = await vision.PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetBuffer: files.model.slice(), delegate: order[i] },
          runningMode: "VIDEO",
          numPoses: 1,
          minPoseDetectionConfidence: 0.5,
          minPosePresenceConfidence: 0.5,
          minTrackingConfidence: 0.5
        });
        return { landmarker: landmarker, delegate: order[i] };
      } catch (error) {
        lastError = error;
      }
    }
    throw lastError || new Error("The AI couldn't start.");
  }

  window.CoachVisionAi = {
    totalBytes: TOTAL,
    getFiles: getFiles,
    clearFiles: clearFiles,
    createLandmarker: createLandmarker
  };
})();
`;

/** A blank page that only downloads and saves the AI files. */
export const POSE_AI_PREFETCH_HTML = `<!doctype html>
<html><head><meta charset="utf-8" /></head>
<body>
<script>${POSE_AI_LOADER_JS}</script>
<script>
  (function () {
    function post(payload) {
      if (window.ReactNativeWebView) {
        window.ReactNativeWebView.postMessage(JSON.stringify(payload));
      }
    }
    window.CoachVisionAi.getFiles(function () {}).then(
      function () { post({ type: "aiPrefetched" }); },
      function (error) { post({ type: "aiPrefetchFailed", message: String(error && error.message || error) }); }
    );
  })();
</script>
</body></html>`;
