// A few workers load side by side. Tabs still open in the order given.
// The logical run owns its immutable packed records, even when several views share them.
const sessions = [], decodeText = new TextDecoder();
let active, importJob, nextId = 0;

function traceReader(session) {
  // Expanding every warp into objects would more than quadruple memory for large traces.
  const expanded = new Map();
  let count = 0;
  function unpack(row) {
    if (!row) return;
    if (expanded.has(row)) return {...expanded.get(row)};
    const {events,intervals,start,clock,payloads,...decoded} = row;
    decoded.events = new Array(events.length/3);
    for (let i=0; i<events.length; i+=3)
      decoded.events[i/3] = [start+events[i],events[i+1],clock+events[i+2]];
    for (let i=0; i<payloads.length; i+=2) decoded.events[payloads[i]].push(payloads[i+1]);
    decoded.intervals = new Array(intervals.length/2);
    for (let i=0; i<intervals.length; i+=2) decoded.intervals[i/2] = [intervals[i],intervals[i+1]];
    expanded.set(row,decoded);
    count += decoded.events.length;
    while (count > 100000 || expanded.size > 512) {
      const oldest = expanded.keys().next().value;
      count -= oldest.events.length/3;
      expanded.delete(oldest);
    }
    // The CTA inspector attaches tasks and converts interval indices to spans.
    return {...decoded};
  }
  return {
    row(id,warp) {return unpack(session.records.get(id).rows.find(row => row.warp === warp));},
    rows(id) {return session.records.get(id).rows.map(unpack);},
    block(id) {
      if (id === 'capture-data') return session.index;
      if (id === 'task-names') return session.names;
      if (id === 'compare-data') return session.compare ?? null;
      const record = session.records.get(id);
      if (record instanceof Uint8Array) return JSON.parse(decodeText.decode(record));
      return {rows:record.rows.map(unpack),async:record.async && JSON.parse(decodeText.decode(record.async))};
    }
  };
}

function showTabs() {
  ui.traceTabs.replaceChildren();
  for (const session of sessions) {
    const tab = document.createElement('div');
    tab.className = 'traceTab'+(session === active ? ' active' : '');
    const open = button(session.name,() => loadSession(session));
    open.title = session.name+' · '+fmt(session.events)+' events\n'+session.index[0].kernel;
    open.setAttribute('aria-pressed',session === active);
    const close = button('×',() => {
      const position = sessions.indexOf(session);
      sessions.splice(position,1);
      if (active === session) loadSession(sessions[Math.min(position,sessions.length-1)]);
      else showTabs();
    });
    close.setAttribute('aria-label','Close '+session.name);
    tab.append(open,close);
    ui.traceTabs.append(tab);
  }
  const selected = ui.traceTabs.querySelector('.active');
  if (selected) ui.traceTabs.scrollLeft = selected.offsetLeft-ui.traceTabs.offsetLeft-ui.traceTabs.clientWidth/2;
  ui.combine.disabled = sessions.filter(s => s.index.every(c => !c.passIndex)).length < 2;
  ui.combine.title = ui.combine.disabled ? 'Open two or more individual profiling runs' : 'Align profiling runs';
  refreshCompareAvailability();
}

function loadSession(next) {
  if (active === next) {
    if (next) ui.hierarchyTab.click();
    return;
  }
  if (active) {
    const ranks = !ui.rankOverview.hidden;
    // A hidden tree has no scroll position to save.
    showPage(ui.hierarchyTab);
    const {first,last,begin,end,label,groupId,item,peer} = selection ?? {};
    active.last = {capture:+ui.capture.value,tree:treeView.save(),ranks,tab:detailsTab,sm:currentSM,finding,
      cta:currentCTA?.cta.join(','),region:currentCTA && view.slice(),
      hit:selection && {first,last,begin,end,label,groupId,item,peer},costs:!ui.taskBreakdown.hidden,
      counters:ui.pmToggle.getAttribute('aria-pressed') === 'true',
      sample:ui.samplePanel.hidden ? null : {...ui.samplePanel.dataset,bins:ui.sampleBins.value},
      taskWarp:ui.taskWarp.value,work:ui.workPicker.value,cycles:ui.nsPanel.hidden ? [cycleBegin,cycleEnd] : null,
      mode:ui.mapMode.value,warp:ui.mapWarp.value,layer:ui.alignedTab.getAttribute('aria-pressed') === 'true' ?
        'aligned' : ui.probesTab.getAttribute('aria-pressed') === 'true' ? 'probes' : 'tasks'};
  }
  active = next;
  ui.workspace.hidden = !next;
  ui.welcome.hidden = !!next;
  ui.jointInfo.hidden = !next?.sources;
  ui.jointInfo.firstElementChild.textContent = next?.summary ?? '';
  clearClocks();
  ui.facts.hidePopover();
  ui.taskBreakdown.hidden = ui.cycleTip.hidden = true;
  ui.toggleCosts.setAttribute('aria-expanded',false);
  treeView?.dispose();
  treeView = mapRender = mapTasks = passRows = passAnchors = selection = finding = listed = code = capture = currentCTA = dragStart = null;
  reader = next ? traceReader(next) : null;
  showTabs();
  if (!next) {
    captures = rows = cycleRows = mapRows = gaps = [];
    blocks = sms = workNames = undefined;
    document.title = 'AIKET · Kernel timeline';
    return;
  }
  const last = next.last;
  ui.probesTab.setAttribute('aria-pressed',last?.layer === 'probes');
  ui.alignedTab.setAttribute('aria-pressed',last ? last.layer === 'aligned' : next.index.some(c => c.passIndex));
  selectDetails('clocks');
  startReport(last?.capture ?? 0,last);
  if (!last) return;
  currentSM = last.sm;
  if (currentCTA) restoreCTA(last);
  // Selecting its event also restores the finding. Otherwise restore the selection itself.
  if (last.finding) showFinding(last.finding);
  if (last.hit) {
    const {first,last:finalWarp,begin,end,label,groupId,item,peer} = last.hit;
    if (peer) inspectPeer(...peer);
    else if (groupId != null) inspectGroup(groupId,false);
    else if (item != null && !last.finding) inspect(rows[first],item);
    else if (item == null) select(first,finalWarp,begin,end,label);
  }
  // Selecting set the map to the selected warp. The user may have chosen another one since.
  ui.mapWarp.value = last.warp;
  treeView.adopt();
  selectDetails(last.tab);
  drawDetails();
  if (last.ranks) ui.rankTab.click();
}

function restoreCTA(last) {
  ui.mapMode.value = last.mode;
  if (last.counters) ui.pmToggle.click();
  if (last.sample) {
    ui.sampleBins.value = last.sample.bins;
    inspectSample(+last.sample.window,sampleTracks[+last.sample.track]);
  }
  if (!ui.tasks.hidden && last.taskWarp) {
    ui.taskWarp.value = last.taskWarp;
    const epoch = last.work ? capture.taskKey?.index[last.taskWarp+'/'+last.work] : null;
    taskBreakdown(rows[+last.taskWarp],epoch);
    if (last.costs) ui.toggleCosts.click();
  }
  if (last.cycles && !ui.cyclePanel.hidden) {
    setCycles(last.cycles[0],last.cycles[1]-last.cycles[0]);
    setAxis(true);
  }
}

function progressText({launches,launch,done,events,read}) {
  // Launches decode side by side but arrive in order. Report the one that is arriving.
  const [name,total] = launches[launch] ?? [], parts = [];
  if (launches.length > 1) parts.push((launch+1)+' of '+launches.length+' launches',name);
  parts.push(total ? done+' of '+fmt(total)+' CTAs' : read == null ? fmt(done)+' CTAs' : Math.floor(100*read)+'%');
  if (events) parts.push(fmt(events)+' events');
  return parts.join(' · ');
}

function importTrace(source,job,report) {
  return new Promise((resolve,reject) => {
    const keys = source.files?.map(f => f.name);
    if (keys && new Set(keys).size !== keys.length) throw Error('Duplicate files. Drop separate capture folders.');
    if (keys && !keys.includes('patched.json')) throw Error('Missing patched.json. Drop the full capture folder.');
    if (keys && !keys.some(k => k.startsWith('ranks/trace_')) &&
        (!keys.includes('launch.json') || !keys.some(k => k.startsWith('trace.bin'))))
      throw Error('Missing launch.json or trace.bin. Drop the full capture folder.');
    const worker = new Worker('/loader.js');
    const stop = () => {job.stops.delete(cancel); worker.terminate();};
    const cancel = () => {stop(); reject(new DOMException('Cancelled','AbortError'));};
    job.stops.add(cancel);
    worker.onerror = event => {stop(); reject(Error(event.message));};
    worker.onmessage = ({data}) => {
      if (data.progress) return report(progressText(data));
      stop();
      if (data.error) return reject(Error(data.error));
      const prefix = ++nextId+'/';
      const records = new Map();
      for (const [key,value] of data.records) records.set(prefix+key,value);
      for (const launch of data.index) {
        launch.codeId = prefix+launch.codeId;
        for (const block of launch.blocks) block.id = prefix+block.id;
        if (source.files) launch.passName = source.name;
        if (!launch.title && launch.kernel.length > 70) launch.title = source.name;
      }
      if (data.compare) {
        for (const launch of data.compare) {
          launch.codeId = prefix+launch.codeId;
          for (const block of launch.blocks) block.id = prefix+block.id;
        }
      }
      resolve({...data,records,name:source.name});
    };
    worker.postMessage(source);
  });
}

const rawInput = /^(?:patched\.json|launch\.json|pm\.json|trace\.bin(?:\.gz)?|ranks\/(?:(?:launch|pm)_[\w.-]+\.json|trace_[\w.-]+\.bin(?:\.gz)?))$/;
function groupFiles(files) {
  const groups = new Map(), sources = [];
  for (const file of files) {
    if (!file.webkitRelativePath && /\.(?:html|jsonl(?:\.gz)?)$/i.test(file.name)) {
      sources.push({file,name:file.name.replace(/(?:\.aiket)?\.jsonl(?:\.gz)?$|\.html$/i,'')});
      continue;
    }
    const path = file.webkitRelativePath.split('/');
    path.pop();
    const name = path.at(-1) === 'ranks' ? path.pop()+'/'+file.name : file.name;
    if (!rawInput.test(name)) continue;
    const group = path.join('/') || 'Capture';
    if (!groups.has(group)) groups.set(group,[]);
    groups.get(group).push({file,name});
  }
  for (const [name,files] of groups) sources.push({name,files});
  return sources;
}

async function readFolder(folder,path,sources) {
  const listing = folder.createReader(), entries = [];
  for (;;) {
    const chunk = await new Promise((resolve,reject) => listing.readEntries(resolve,reject));
    if (!chunk.length) break;
    entries.push(...chunk);
  }
  if (!entries.some(e => e.isFile && e.name === 'patched.json')) {
    for (const child of entries) if (child.isDirectory && !child.name.startsWith('.'))
      await readFolder(child,path+'/'+child.name,sources);
    return;
  }
  const files = [];
  for (const child of entries) {
    if (child.isDirectory && child.name === 'ranks') {
      const ranks = child.createReader();
      for (;;) {
        const batch = await new Promise((resolve,reject) => ranks.readEntries(resolve,reject));
        if (!batch.length) break;
        for (const entry of batch) if (entry.isFile && rawInput.test('ranks/'+entry.name))
          files.push({name:'ranks/'+entry.name,file:await new Promise((resolve,reject) => entry.file(resolve,reject))});
      }
    } else if (child.isFile && rawInput.test(child.name))
      files.push({name:child.name,file:await new Promise((resolve,reject) => child.file(resolve,reject))});
  }
  sources.push({name:path,files});
}

const PARALLEL_LOADS = 3;  // Each one holds a decoder process and a worker with one trace.
async function openFiles(collect) {
  if (importJob) {
    importJob.queue.push(collect);
    ui.cancelLoad.textContent = 'Cancel · '+importJob.queue.length+' queued';
    return;
  }
  const job = importJob = {queue:[collect],stops:new Set(),cancel() {
    job.aborted = true;
    for (const stop of [...job.stops]) stop();
  }};
  ui.statusLine.hidden = false;
  ui.statusLine.classList.remove('error');
  ui.statusText.textContent = 'Reading folders…';
  ui.cancelLoad.textContent = 'Cancel';
  const failures = [];
  try {
    while (job.queue.length && !job.aborted) {
      const request = job.queue.shift();
      ui.cancelLoad.textContent = job.queue.length ? 'Cancel · '+job.queue.length+' queued' : 'Cancel';
      let sources;
      try {
        sources = await request();
        if (!sources.length) throw Error('Open a capture folder with patched.json, launch.json and trace.bin, or an AIKET report.');
      } catch (error) {
        failures.push(error.message);
        continue;
      }
      let opened = false, current;
      const loads = [];
      function start(position) {
        const source = sources[position];
        const label = (sources.length > 1 ? (position+1)+' / '+sources.length+' · ' : '')+source.name;
        const load = {status:'Opening '+label};
        // Settle to a trace or an error, so that an early failure waits for its turn.
        load.result = importTrace(source,job,progress => {
          load.status = label+' · '+progress;
          if (load === current) ui.statusText.textContent = load.status;
        }).then(session => ({session}),error => ({error}));
        return load;
      }
      for (const [position,source] of sources.entries()) {
        if (job.aborted) break;
        for (let ahead=position; ahead<Math.min(position+PARALLEL_LOADS,sources.length); ahead++)
          loads[ahead] ??= start(ahead);
        current = loads[position];
        ui.statusText.textContent = current.status;
        const {session,error} = await current.result;
        if (job.aborted) break;
        if (error) {
          failures.push(source.name+' · '+error.message);
          continue;
        }
        let serial = 2;
        while (sessions.some(s => s.name === session.name)) session.name = source.name+' ('+(serial++)+')';
        const previous = active;
        sessions.push(session);
        try {
          if (!opened || !active) loadSession(session);
          else showTabs();
          opened = true;
        } catch (error) {
          sessions.pop();
          loadSession(previous);
          failures.push(source.name+' · '+error.message);
        }
      }
    }
  } finally {
    importJob = null;
    ui.statusLine.hidden = !failures.length;
    ui.statusLine.classList.toggle('error',!!failures.length);
    ui.statusText.textContent = failures.join('  /  ');
    ui.cancelLoad.textContent = 'Dismiss';
  }
}
ui.cancelLoad.onclick = () => {if (importJob) importJob.cancel(); else ui.statusLine.hidden = true;};
ui.pickFile.onclick = ui.addTrace.onclick = () => ui.fileInput.click();
ui.pickFolder.onclick = ui.addFolder.onclick = () => ui.folderInput.click();
ui.fileInput.onchange = ui.folderInput.onchange = event => {
  const files = [...event.target.files];
  event.target.value = '';
  if (files.length) openFiles(() => groupFiles(files));
};
ui.shortcuts.onclick = () => ui.keyDialog.showModal();
ui.closeKeys.onclick = () => ui.keyDialog.close();
ui.compareBtn.onclick = () => ui.compareTab.click();
window.addEventListener('dragover',event => {
  event.preventDefault();
  if (event.dataTransfer.types.includes('Files')) document.body.classList.add('dropping');
});
window.addEventListener('dragleave',event => {if (!event.relatedTarget) document.body.classList.remove('dropping');});
window.addEventListener('drop',event => {
  event.preventDefault();
  document.body.classList.remove('dropping');
  const entries = [...event.dataTransfer.items].filter(item => item.kind === 'file').map(item => item.webkitGetAsEntry?.());
  const files = [...event.dataTransfer.files];
  openFiles(async () => {
    const sources = groupFiles(files.filter((file,i) => !entries[i]?.isDirectory));
    for (const entry of entries) if (entry?.isDirectory) await readFolder(entry,entry.name,sources);
    return sources;
  });
});
document.title = 'AIKET · Kernel timeline';
fetch('/initial').then(response => response.json()).then(names => {
  if (names.length) openFiles(() => names.map((name,initial) => ({name,initial})));
});

// Passes share code locations, never a physical clock. A Work ID can move between CTAs.
function mismatch(base,peer) {
  if (base.index.length !== peer.index.length) return 'rank count';
  for (const [rank,launch] of base.index.entries()) {
    const other = peer.index[rank];
    if (!launch.image || !other.image) return 'unverified binary';
    for (const key of ['kernel','image','arch','rank','grid','block','cluster','warps_per_cta'])
      if (JSON.stringify(launch[key]) !== JSON.stringify(other[key])) return key;
  }
  return '';
}
const markerPC = (launch,id) => launch.pcs[id]+'/'+launch.sites[id][1];
let editing, annotation;
function selectedRuns() {
  return [...ui.joinList.querySelectorAll('input:checked')].map(input => input.run);
}
function matchingOptions(preset) {
  const runs = selectedRuns(), launches = runs.flatMap(run => run.index);
  const markers = launches.map(launch => {
    const options = new Map();
    for (const [id,name] of Object.entries(launch.markers)) {
      if (launch.pcs[id] == null) continue;
      const key = markerPC(launch,id);
      options.set(key,options.has(key) ? null : {id,name,pc:launch.pcs[id]});
    }
    return options;
  });
  const selected = preset ?? [...ui.keyList.querySelectorAll('input:checked')].map(c => c.value);
  ui.keyList.replaceChildren();
  for (const [key,marker] of markers[0] ?? []) {
    if (!markers.every(options => options.get(key))) continue;
    const label = document.createElement('label'), box = document.createElement('input');
    box.type = 'checkbox';
    box.value = key;
    box.checked = selected.includes(key);
    const pc = document.createElement('small');
    pc.textContent = hex(marker.pc);
    label.append(box,marker.name,pc);
    if (launches[0].site_kinds[marker.id]) ui.keyList.append(label);
    else ui.keyList.prepend(label);
  }
  if (!ui.keyList.children.length) ui.keyList.textContent = 'No shared payload markers. Matching stays within the same CTA.';
  const commonPCs = new Set(Object.values(launches[0]?.pcs ?? {}));
  for (const launch of launches.slice(1)) {
    const present = new Set(Object.values(launch.pcs));
    for (const pc of commonPCs) if (!present.has(pc)) commonPCs.delete(pc);
  }
  ui.stopCandidates.replaceChildren(...[...commonPCs].sort((a,b) => a-b).map(pc => option('',hex(pc))));
  const issue = runs.slice(1).map(run => mismatch(runs[0],run)).find(Boolean);
  ui.joinError.textContent = issue ? 'Cannot align these runs · '+issue+'. They remain available in separate tabs.' : '';
  ui.joinScope.textContent = runs.length+' passes · '+fmt(runs.reduce((total,run) => total+run.events,0))+' events';
  ui.joinSettings.hidden = ui.joinPasses.disabled = !!issue || runs.length < 2;
}

ui.combine.onclick = ui.editJoint.onclick = event => {
  editing = event.currentTarget === ui.editJoint ? active : null;
  const candidates = sessions.filter(s => s.index.every(c => !c.passIndex));
  const pool = [...new Set([...(editing?.sources ?? []),...candidates])];
  const base = editing?.sources[0] ?? (pool.includes(active) ? active : pool[0]);
  const settings = editing?.settings;
  ui.joinList.replaceChildren();
  for (const run of pool) {
    const label = document.createElement('label'), box = document.createElement('input');
    box.type = 'checkbox';
    box.run = run;
    box.checked = editing ? editing.sources.includes(run) : !mismatch(base,run) || run === base;
    const name = document.createElement('span'), stats = document.createElement('code');
    name.textContent = run.name;
    name.title = run.index[0].kernel;
    stats.textContent = fmt(run.events)+' events · '+run.index.length+' rank'+(run.index.length === 1 ? '' : 's');
    label.append(box,name,stats);
    ui.joinList.append(label);
  }
  const launch = base.index[0];
  const keys = Object.keys(launch.taskKey?.sites ?? {}).map(id => markerPC(launch,id));
  ui.stopPC.value = settings?.stop ?? [...new Set(Object.values(launch.taskKey?.ends ?? {}))].map(hex).join(' ');
  annotation = {names:settings?.names ?? {},roles:settings?.roles ?? {}};
  ui.labelText.value = settings?.text ?? '';
  ui.labelsInput.value = '';
  ui.labelsSummary.textContent = settings?.labels ?? '';
  ui.extraLabels.open = false;
  matchingOptions(settings?.keys ?? keys);
  ui.joinDialog.showModal();
};
ui.joinList.onchange = () => matchingOptions();
ui.closeJoin.onclick = () => ui.joinDialog.close();
ui.joinDialog.onclose = () => {ui.joinList.replaceChildren(); editing = annotation = null;};
ui.labelsInput.onchange = async event => {
  ui.joinError.textContent = '';
  const files = [...event.target.files];
  try {
    for (const file of files) {
      const labels = JSON.parse(await file.text());
      if (Array.isArray(labels) && labels.every(line => typeof line === 'string')) {
        ui.labelText.value = labels.join('\n');
        continue;
      }
      const mapping = labels?.roles ?? labels;
      if (!mapping || typeof mapping !== 'object' || Array.isArray(mapping) ||
          !Object.entries(mapping).every(([id,name]) => /^\d+$/.test(id) && typeof name === 'string'))
        throw Error('Expected a label list or an ID-to-name dictionary in '+file.name);
      if (labels.roles) annotation.roles = mapping;
      else annotation.names = mapping;
    }
    ui.labelsSummary.textContent = fmt(Object.keys(annotation.names).length)+' work names · '+
      fmt(Object.keys(annotation.roles).length)+' warp roles';
  } catch (error) {
    ui.joinError.textContent = error.message;
  }
};

function indexWork(launch,records,keys,stops) {
  if (!keys.length) return null;
  const sites = Object.fromEntries(Object.entries(launch.markers).filter(([id]) => keys.includes(markerPC(launch,id))));
  const ends = Object.fromEntries(Object.entries(launch.pcs).filter(([,pc]) => stops.includes(pc)));
  if (stops.some(pc => !Object.values(ends).includes(pc))) throw Error('Each end PC must be recorded in every layout.');
  if (Object.keys(sites).some(id => id in ends)) throw Error('A work marker cannot also end its own task.');
  const index = {};
  for (const [position,block] of launch.blocks.entries()) {
    for (const {warp,events,payloads} of records.get(block.id).rows) {
      let stop = events.length/3;
      for (let i=payloads.length-2; i>=0; i-=2) {
        const first = payloads[i];
        if (!(events[3*first+1] in sites)) continue;
        const key = warp+'/'+payloads[i+1];
        if (stops.length) {
          for (let order=first+1; order<stop; ++order) {
            if (!(events[3*order+1] in ends)) continue;
            stop = order;
            break;
          }
        }
        index[key] = key in index ? null : [position,first,stop];
        stop = first;
      }
    }
  }
  return {sites,ends,index};
}

function reconstruct(sources,settings) {
  const records = new Map(), index = [], names = {}, labels = new Map(), used = new Set();
  for (const line of settings.text.split('\n').map(s => s.trim()).filter(Boolean)) {
    const match = /^(.+?)=(0x[0-9a-f]+)-(0x[0-9a-f]+)$/i.exec(line);
    if (!match || !match[1].trim()) throw Error('Expected NAME=0xPC-0xPC · '+line);
    const key = Number(match[2])+':'+Number(match[3]);
    if (labels.has(key)) throw Error('Repeated interval · '+line);
    labels.set(key,match[1].trim());
  }
  const stops = settings.stop.split(/[,\s]+/).filter(Boolean);
  if (stops.length && !settings.keys.length) throw Error('Choose a work marker before adding an end PC.');
  if (stops.some(s => !/^0x[0-9a-f]+$/i.test(s))) throw Error('Expected hexadecimal end PCs, such as 0x200.');
  for (const [passIndex,source] of sources.entries()) {
    for (const [id,record] of source.records) records.set(id,record);
    Object.assign(names,source.names);
    for (const launch of source.index) {
      const taskKey = indexWork(launch,records,settings.keys,stops.map(Number));
      const tasks = {...launch.tasks};
      for (const [pair,task] of Object.entries(tasks)) {
        const [begin,end] = pair.split(':');
        const key = launch.pcs[begin]+':'+launch.pcs[end];
        if (!labels.has(key)) continue;
        tasks[pair] = {...task,name:labels.get(key),annotated:true};
        used.add(key);
      }
      index.push({...launch,passIndex,passName:source.name,taskKey,tasks,roles:{...launch.roles,...settings.roles}});
    }
  }
  const events = sources.reduce((total,run) => total+run.events,0);
  let summary = sources.length+' passes · ';
  if (settings.keys.length) {
    let matched = 0, moved = 0;
    for (const launch of sources[0].index) {
      const peers = index.filter(c => c.rankIndex === launch.rankIndex);
      for (const [key,epoch] of Object.entries(peers[0].taskKey.index)) {
        if (!epoch || !peers.every(c => c.taskKey.index[key])) continue;
        matched++;
        const original = launch.blocks[epoch[0]].cta.join(',');
        if (peers.some(c => c.blocks[c.taskKey.index[key][0]].cta.join(',') !== original)) moved++;
      }
    }
    if (!matched) throw Error('No shared unique work IDs. Check the marker, input and warp roles.');
    summary += fmt(matched)+' shared warp / work IDs · '+fmt(moved)+' changed CTA';
  } else summary += 'Matching by rank, CTA and warp';
  if (labels.size) summary += ' · '+used.size+' / '+labels.size+' labels used';
  return {name:'Aligned · '+sources.map(s => s.name).join(' + '),sources,settings,summary,events,
          records,index,names:{...names,...settings.names}};
}
ui.joinPasses.onclick = () => {
  // Start from the coarsest recording so the extra boundaries are immediately visible.
  const sources = selectedRuns().sort((a,b) => a.events-b.events);
  const settings = {...annotation,keys:[...ui.keyList.querySelectorAll('input:checked')].map(c => c.value),
    text:ui.labelText.value,labels:ui.labelsSummary.textContent,stop:ui.stopPC.value.trim()};
  let joint;
  try {
    joint = reconstruct(sources,settings);
  } catch (error) {
    ui.joinError.textContent = error.message;
    return;
  }
  if (editing) sessions.splice(sessions.indexOf(editing),1,joint);
  else sessions.push(joint);
  ui.joinDialog.close();
  loadSession(joint);
};
