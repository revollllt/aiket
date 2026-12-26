'use strict';

// The loader owns parsing and compaction. Only transfer complete CTA blocks to the UI.
const encoder = new TextEncoder();
function packCTA(text, transfers) {
  // The exporter writes the rows, then the async analysis. That second half is most of the text
  // and only an opened CTA needs it, so keep it as JSON.
  const split = text.indexOf('],"async":');
  if (split < 0) throw Error('Unknown CTA block layout. Export the trace again with this version of AIKET.');
  const detail = JSON.parse(text.slice(0,split)+']}'), rest = text.slice(split+10,-1);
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
  detail.async = rest === 'null' ? null : encoder.encode(rest);
  if (detail.async) transfers.push(detail.async.buffer);
  return detail;
}

async function loadTrace({file,files,initial}) {
  // Each launch is [name, CTAs in its grid]. A prepared file does not say how much is to come.
  let stream, launches = [], bytes = 0;
  const html = file && /\.html$/i.test(file.name);
  if (file) {
    stream = file.stream().pipeThrough(new TransformStream({transform(chunk,sink) {
      bytes += chunk.length;
      sink.enqueue(chunk);
    }}));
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
    launches = JSON.parse(response.headers.get('X-Aiket-Launches'));
    postMessage({progress:true,launches,launch:0,done:0,events:0});
  }
  const reader = stream.pipeThrough(new TextDecoderStream()).getReader();
  const pieces = [], records = new Map(), transfers = [];
  const frame = html ? /^\s*<script id="([a-z0-9-]+)" type="application\/json">(.+)<\/script>\s*$/ :
    /^\["([a-z0-9-]+)",(.+)\]\s*$/;
  let events = 0, last = 0;
  for (;;) {
    const {done,value} = await reader.read().catch(error => {
      throw file ? error : Error('The viewer server stopped sending this trace. Check its terminal.');
    });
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
        const detail = packCTA(match[2],transfers);
        for (const row of detail.rows) events += row.events.length/3;
        records.set(id,detail);
        if (performance.now()-last > 100) {
          const [launch,position] = id.split('-').slice(-2).map(Number);
          postMessage({progress:true,launches,launch,done:position+1,events,read:file ? bytes/file.size : null});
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
    throw Error(file ? 'Missing data blocks. Open an AIKET capture folder or a recent AIKET report.' :
      'The trace is incomplete. Check the terminal of the viewer server.');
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
