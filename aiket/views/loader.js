'use strict';

// The loader owns parsing and compaction. Only transfer complete CTA blocks to the UI.
const encoder = new TextEncoder();
function packCTA(detail, transfers) {
  for (const row of detail.rows) {
    const events = row.events;
    const start = events[0]?.[0] ?? 0, clock = events[0]?.[2] ?? 0;
    const wide = events.some(e => e[0]-start < 0 || e[0]-start > 0xffffffff ||
                                  e[2]-clock < 0 || e[2]-clock > 0xffffffff);
    const packed = wide ? new Float64Array(events.length*3) : new Uint32Array(events.length*3);
    const payloads = [];
    for (let i=0; i<events.length; ++i) {
      const e = events[i];
      packed[i*3] = e[0]-start;
      packed[i*3+1] = e[1];
      packed[i*3+2] = e[2]-clock;
      // A 64-bit payload is already a decimal string. Keep it distinct from zero and absent payloads.
      if (e.length > 3) payloads.push(i,e[3]);
    }
    const pairs = new Uint32Array(2*row.intervals.length);
    for (let i=0; i<row.intervals.length; ++i) {
      pairs[2*i] = row.intervals[i][0];
      pairs[2*i+1] = row.intervals[i][1];
    }
    row.start = start;
    row.clock = clock;
    row.payloads = payloads;
    row.events = packed;
    row.intervals = pairs;
    transfers.push(packed.buffer,pairs.buffer);
  }
  if (detail.async) {
    detail.async = encoder.encode(JSON.stringify(detail.async));
    transfers.push(detail.async.buffer);
  }
  return detail;
}

async function loadTrace({file,files,initial}) {
  let stream;
  const html = file && /\.html$/i.test(file.name);
  if (file) {
    stream = file.stream();
    if (/\.gz$/i.test(file.name)) stream = stream.pipeThrough(new DecompressionStream('gzip'));
  } else {
    const options = {method:'POST'};
    if (files) {
      const header = JSON.stringify(files.map(({name,file}) => [name,file.size]))+'\n';
      options.body = new Blob([header,...files.map(entry => entry.file)],{type:'application/octet-stream'});
    }
    const response = await fetch(files ? '/decode' : '/initial/'+initial,options);
    if (!response.ok) throw Error(response.status===400 ? await response.text() :
      'Capture import failed ('+response.status+'). Check the local viewer connection.');
    stream = response.body;
  }
  const reader = stream.pipeThrough(new TextDecoderStream()).getReader();
  const pieces = [], records = new Map(), transfers = [];
  const frame = html ? /^\s*<script id="([a-z0-9-]+)" type="application\/json">(.+)<\/script>\s*$/ :
    /^\["([a-z0-9-]+)",(.+)\]\s*$/;
  let count = 0, events = 0, last = 0;
  for (;;) {
    const {done,value} = await reader.read();
    const lines = (done ? '\n' : value).split('\n');
    for (let i=0; i<lines.length-1; i++) {
      pieces.push(lines[i]);
      const line = pieces.join('');
      pieces.length = 0;
      const match = frame.exec(line);
      if (!match) {
        if (html || !line.trim()) continue;
        throw Error('Expected AIKET JSON Lines. For a raw capture, open its directory.');
      }
      const id = match[1];
      if (records.has(id)) throw Error('Duplicate data block '+id);
      if (id==='error') throw Error(JSON.parse(match[2]));
      if (id.startsWith('cta-') || id.startsWith('cmp-cta-')) {
        const detail = packCTA(JSON.parse(match[2]),transfers);
        for (const row of detail.rows) events += row.events.length/3;
        records.set(id,detail);
        count++;
        if (performance.now()-last > 100) {
          postMessage({progress:true,count,events});
          last = performance.now();
        }
      } else if (id.startsWith('code-data') || id.startsWith('cmp-code-data')) {
        // Keep cold SASS and operand tables out of the object graph until the first inspection.
        const code = encoder.encode(match[2]);
        records.set(id,code);
        transfers.push(code.buffer);
      } else if (id==='capture-data' || id==='task-names' || id==='compare-data') {
        records.set(id,JSON.parse(match[2]));
      }
    }
    if (done) break;
    pieces.push(lines.at(-1));
  }
  const index = records.get('capture-data'), names = records.get('task-names') ?? {}, compare = records.get('compare-data') ?? null;
  records.delete('capture-data');
  records.delete('task-names');
  records.delete('compare-data');
  if (!index?.length || index.some(c => !c.tasks || !c.roles || !records.has(c.codeId) ||
      c.blocks.some(b => !b.unpaired || !records.has(b.id))))
    throw Error('Missing data blocks. Open an AIKET capture folder or a recent AIKET report.');
  // Discover potential task markers for older reports, which only stored this on the code side.
  const decoder = new TextDecoder();
  for (const launch of index) {
    if (launch.markers) continue;
    const code = JSON.parse(decoder.decode(records.get(launch.codeId)));
    launch.markers = Object.fromEntries(Object.entries(code.sites).filter(([,site]) =>
      site.has_payload && ['point','mark'].includes(site.phase)).map(([id,site]) => [id,site.name]));
  }
  postMessage({index,records,names,compare,events},transfers);
}
onmessage = event => loadTrace(event.data).catch(error => postMessage({error:error.message}));
