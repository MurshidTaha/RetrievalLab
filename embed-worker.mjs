let extractor;
const model = "Xenova/all-MiniLM-L6-v2";
self.onmessage = async ({data}) => {
  try {
    if (!extractor) {
      const {pipeline, env} = await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js");
      env.allowLocalModels = false;
      env.backends.onnx.wasm.numThreads = 1;
      extractor = await pipeline("feature-extraction", model, {device:"wasm", dtype:"q8", progress_callback: p => {
        if (p.status === "progress") self.postMessage({type:"progress",message:`Downloading ${p.file}: ${Math.round(p.progress || 0)}%`});
      }});
    }
    const vectors = [];
    for (let i=0;i<data.texts.length;i+=8) {
      self.postMessage({type:"progress",message:`Embedding ${Math.min(i+8,data.texts.length)} of ${data.texts.length} texts…`});
      const result = await extractor(data.texts.slice(i,i+8), {pooling:"mean",normalize:true});
      vectors.push(...result.tolist());
    }
    self.postMessage({type:"result",id:data.id,vectors});
  } catch (error) {
    self.postMessage({type:"error",id:data.id,message:String(error.message || error)});
  }
};
