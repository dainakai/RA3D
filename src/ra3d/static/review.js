'use strict';
const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="csrf-token"]').content;
let events=[],current=null,detail=null,offset=0,total=0,angle=.65,tilt=.48,drag=null,playing=null,selection=0;
const canvas=$('trajectory'),ctx=canvas.getContext('2d');
function feedback(message,error=false){$('feedback').textContent=message;$('feedback').classList.toggle('error',error);}
async function api(path,data){const response=await fetch(path,{method:data===undefined?'GET':'POST',headers:data===undefined?{}:{'Content-Type':'application/json','X-CSRF-Token':token},body:data===undefined?undefined:JSON.stringify(data)});let value;try{value=await response.json();}catch{throw new Error(`Request failed (${response.status})`);}if(!response.ok)throw new Error(value.error||`Request failed (${response.status})`);return value;}
function endpoint(id,suffix=''){return '/api/events/'+encodeURIComponent(id)+suffix;}
function trackNames(row) {
  if (row.review_triplet) return `A ${row.small_parent_track_id} + B ${row.large_parent_track_id} → C ${row.child_track_id}`;
  return `A ${row.vanished_track_id} → B ${row.survivor_track_id}`;
}
function describeEvent(row, later = false) {
  const labels = row.review_triplet
    ? ['A · smaller parent', 'B · larger parent', 'C · child']
    : ['A · vanishing track', 'B · surviving track'];
  const legend = $('trajectory-legend');
  legend.replaceChildren();
  labels.forEach((label, i) => {
    const dot = document.createElement('span');
    dot.className = 'dot ' + ['amber', 'cyan', 'leaf'][i];
    legend.append(dot, label);
  });
  const frames = row.review_triplet
    ? `Parents at ${row.parent_frame} · child at ${row.review_frame}` + (row.review_frame === row.candidate_frame ? '' : ` · estimated contact at ${row.candidate_frame}`)
    : `Frame ${row.candidate_frame} · raw frame ${row.candidate_frame_raw}`;
  const evidence = row.triplet_action === 'localized'
    ? ` · original pair ${row.vanished_track_id} / ${row.survivor_track_id} at ${row.candidate_frame_raw}`
    : row.triplet_action === 'supported' ? ' · supported by a triplet' : '';
  const identity = Number.isFinite(row.identity_score)
    ? ' · ' + (row.triplet_action === 'supported' ? 'supporting triplet' : 'triplet') +
      ' ID score ' + row.identity_score.toFixed(5)
    : '';
  const alternative = row.competing_rank && row.competing_score > 0 && row.score_before_competition > 0
    ? ` · Lowered from ${row.score_before_competition.toFixed(5)} due to nearby candidate #${row.competing_rank}`
    : '';
  const tripletFrame = row.triplet_frame ?? row.candidate_frame;
  const onset = Number.isFinite(row.prior_contact_frame) && row.prior_contact_frame !== tripletFrame
    ? ` · Triplet contact revised from frame ${row.prior_contact_frame} to ${tripletFrame}` : '';
  $('event-meta').textContent = `${later ? 'Later observation · ' : ''}${frames} · ${trackNames(row)} · score ${Number(row.score).toFixed(5)}${evidence}${identity}${onset}${alternative}`;
  $('movie-hint').textContent = row.review_triplet
    ? 'A yellow border marks the child frame. Circles show measured detections only.'
    : 'A yellow border marks the raw candidate frame. The window spans −10 to +20 frames.';
}
function candidateButton(row) {
  const button = document.createElement('button');
  button.className = 'candidate' + (row.candidate_id === current ? ' active' : '');
  button.type = 'button';
  const state = document.createElement('span');
  state.className = 'state';
  state.textContent = row.review?.label || 'pending';
  const name = document.createElement('strong');
  name.textContent = `#${row.review_rank} · Frame ${row.candidate_frame}`;
  const subtitle = document.createElement('small');
  subtitle.textContent = `${trackNames(row)} · ${Number(row.score).toFixed(4)}`;
  button.append(state, name, subtitle);
  if (Number.isFinite(row.identity_score)) {
    const evidence = document.createElement('span');
    evidence.className = 'identity';
    evidence.textContent = 'Triplet ID score ' + row.identity_score.toFixed(4);
    if (Number.isFinite(row.suggested_identity_score)) {
      evidence.textContent += ' · later ' + row.suggested_identity_score.toFixed(4);
    }
    button.append(evidence);
  }
  button.onclick = () => select(row.candidate_id);
  return button;
}
function drawQueue(){const queue=$('queue');queue.replaceChildren(...events.map(candidateButton));if(!events.length){const p=document.createElement('p');p.textContent='No candidates in this view.';queue.append(p);}}
let queueRequest = 0;
async function refresh(preserve = true) {
  const request = ++queueRequest;
  const order = $('order')?.value || 'score';
  const params = new URLSearchParams({label: $('filter').value, offset, limit: 40, order});
  if ($('later-only')?.checked) params.set('later_only', '1');
  const minimum = $('min-score');
  if (minimum && !minimum.reportValidity()) return;
  if (minimum?.value) params.set('min_score', minimum.value);
  const value = await api('/api/events?' + params);
  if (request !== queueRequest) return;
  total = value.filtered;
  if (offset && offset >= total) {
    offset = Math.max(0, Math.floor((total - 1) / 40) * 40);
    return refresh(false);
  }
  events = value.events;
  $('progress').textContent = `${value.reviewed.toLocaleString()} of ${value.total.toLocaleString()} reviewed`;
  $('bar').max = value.total || 1;
  $('bar').value = value.reviewed;
  $('page').textContent = total ? `${offset+1}–${Math.min(offset+40,total)} / ${total}` : '0 / 0';
  $('previous-page').disabled = offset === 0;
  $('next-page').disabled = offset+40 >= total;
  if ($('queue-hint')) {
    $('queue-hint').textContent = order === 'identity'
      ? 'Scored triplets only. Numbers keep their collision rank.'
      : 'Candidate numbers follow collision rank.';
  }
  drawQueue();
  document.querySelector('.workspace').classList.toggle('empty', !events.length);
  if (!events.length) {
    ++selection;
    current = detail = selectedDetail = null;
    if (playing) $('play').click();
    $('event-title').textContent = 'No matching candidates';
    $('event-meta').textContent = 'Change the queue filters to see other proposals.';
  } else if (!preserve || !events.some(e => e.candidate_id === current)) {
    await select(events[0].candidate_id);
  }
}
let selectedDetail = null;
async function select(id) {
  const ticket = ++selection;
  current = id;
  selectedDetail = null;
  drawQueue();
  const value = await api(endpoint(id));
  if (ticket !== selection) return;
  selectedDetail = value;
  $('event-title').textContent = `Candidate #${value.event.review_rank}`;
  $('review-status').textContent = value.review?.label || 'Unreviewed';
  $('note').value = value.review?.note || '';
  if ($('observation')) {
    $('observation-mode').hidden = !value.later;
    $('observation').value = 'original';
  }
  showObservation();
  feedback('Ready for review.');
}

function showObservation() {
  if (!selectedDetail) return;
  const later = $('observation')?.value === 'later' && !!selectedDetail.later;
  const shown = later ? selectedDetail.later : selectedDetail;
  if (playing) $('play').click();
  detail = shown;
  describeEvent(shown.event, later);
  const frames = shown.tracks.flatMap(t => t.points.map(p => p.frame));
  const slider = $('frame-slider');
  slider.min = frames.length ? Math.min(...frames) : 0;
  slider.max = frames.length ? Math.max(...frames) : 1;
  slider.value = shown.event.review_frame;
  draw();
  const movie = $('movie');
  movie.hidden = true;
  $('movie-placeholder').hidden = false;
  movie.onload = () => {
    if (detail === shown) {
      movie.hidden = false;
      $('movie-placeholder').hidden = true;
    }
  };
  movie.onerror = () => {
    if (detail === shown) {
      movie.hidden = true;
      $('movie-placeholder').hidden = false;
    }
  };
  if (shown.has_movie) movie.src = shown.movie_url;
  else movie.removeAttribute('src');
}
if ($('observation')) $('observation').onchange = showObservation;
function draw(){ctx.clearRect(0,0,canvas.width,canvas.height);ctx.fillStyle='#0d1622';ctx.fillRect(0,0,canvas.width,canvas.height);if(!detail)return;const all=detail.tracks.flatMap(t=>t.points);if(!all.length)return;const bounds={};for(const axis of ['x','y','z']){const values=all.map(p=>p[axis]);bounds[axis]=[Math.min(...values),Math.max(...values)];}const projection=$('projection').value;
const normalize=(p,axis)=>(p[axis]-(bounds[axis][0]+bounds[axis][1])/2)/Math.max(bounds[axis][1]-bounds[axis][0],1);
function project(p){const x=normalize(p,'x'),y=normalize(p,'y'),z=normalize(p,'z');let a,b;if(projection==='xy'){a=x;b=y;}else if(projection==='xz'){a=x;b=-z;}else if(projection==='yz'){a=y;b=-z;}else{a=x*Math.cos(angle)+z*Math.sin(angle);b=y*Math.cos(tilt)+(x*Math.sin(angle)-z*Math.cos(angle))*Math.sin(tilt);}return [320+340*a,230+330*b];}
ctx.strokeStyle='#233446';ctx.lineWidth=1;for(let i=0;i<=4;i++){ctx.beginPath();ctx.moveTo(85+i*117,70);ctx.lineTo(85+i*117,390);ctx.stroke();ctx.beginPath();ctx.moveTo(85,70+i*80);ctx.lineTo(553,70+i*80);ctx.stroke();}
const frame=Number($('frame-slider').value);$('frame-output').value=frame;detail.tracks.forEach((track,index)=>{const color=['#f6c453','#56cfe1','#a6e48c'][index];ctx.strokeStyle=color;ctx.lineWidth=2;ctx.globalAlpha=.45;ctx.beginPath();track.points.forEach((p,i)=>{const [x,y]=project(p);if(i===0||p.frame>track.points[i-1].frame+1)ctx.moveTo(x,y);else ctx.lineTo(x,y);});ctx.stroke();ctx.globalAlpha=1;track.points.filter(p=>p.frame<=frame).forEach(p=>{const [x,y]=project(p);ctx.fillStyle=color;ctx.beginPath();ctx.arc(x,y,p.frame===frame?7:2,0,Math.PI*2);ctx.fill();});const last=track.points.filter(p=>p.frame<=frame).at(-1);if(last){const [x,y]=project(last);ctx.fillStyle=color;ctx.font='bold 14px system-ui';ctx.fillText('ABC'[index],x+10,y-10);}});
ctx.fillStyle = '#9bafc3';
ctx.font = '12px system-ui';
const units = detail.normalized_units;
for (const [i, axis] of ['x', 'y', 'z'].entries()) {
  const depth = axis === 'z';
  const values = bounds[axis].map(value => {
    if (!units) return value;
    return depth ? (value - 1) * units.slice_spacing_um : value * units.pixel_pitch_um;
  });
  const label = units ? 'µm' : (depth ? 'slices' : 'px');
  const span = values.map(x => x.toFixed(1)).join('–');
  ctx.fillText(axis.toUpperCase() + ' ' + span + ' ' + label, 24 + 202 * i, 434, 192);
}
ctx.font = '11px system-ui';
const reference = units ? ' · Z relative to the event origin' : '';
ctx.fillText('Axes scaled independently to fit the event window' + reference, 24, 456);
}
async function move(delta){const index=events.findIndex(e=>e.candidate_id===current)+delta;if(index>=0&&index<events.length)return select(events[index].candidate_id);if(index>=events.length&&offset+40<total){offset+=40;return refresh(false);}if(index<0&&offset>0){offset-=40;await refresh(false);return select(events.at(-1).candidate_id);}}
async function save(label){if(!current || !selectedDetail)return;const id=current,next=events[events.findIndex(e=>e.candidate_id===id)+1]?.candidate_id;try{await api(endpoint(id,'/review'),{label,note:$('note').value});$('review-status').textContent=label;feedback('Assessment saved.');await refresh(true);if($('auto-advance').checked&&next&&events.some(e=>e.candidate_id===next))await select(next);}catch(error){feedback(error.message,true);}}
$('render').onclick = async () => {
  if (!current || !selectedDetail) return;
  const shown = detail;
  const later = shown === selectedDetail.later;
  const button = $('render');
  button.disabled = true;
  button.textContent = 'Reconstructing…';
  feedback('Reconstructing the event movie. This may take a moment.');
  try {
    const path = endpoint(current, later ? '/render?observation=later' : '/render');
    const result = await api(path, {});
    shown.has_movie = true;
    if (detail === shown) {
      $('movie').src = result.url + '?ready=1';
      feedback('Movie ready.');
    } else {
      feedback('Movie saved for the requested observations.');
    }
  } catch (error) {
    feedback(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = 'Build event movie';
  }
};
function changeQueue() {
  if ($('min-score') && !$('min-score').reportValidity()) return;
  offset = 0;
  refresh(false).catch(e => feedback(e.message, true));
}
$('filter').onchange = changeQueue;
if ($('order')) {
  $('order').onchange = changeQueue;
  if ($('later-only')) $('later-only').onchange = changeQueue;
  $('min-score').onchange = changeQueue;
  $('min-score').onkeydown = e => {
    if (e.key === 'Enter') e.target.blur();
  };
}
$('previous-page').onclick=()=>{offset=Math.max(0,offset-40);refresh(false).catch(e=>feedback(e.message,true));};$('next-page').onclick=()=>{offset+=40;refresh(false).catch(e=>feedback(e.message,true));};$('projection').onchange=draw;$('frame-slider').oninput=draw;
$('play').onclick=()=>{if(playing){clearInterval(playing);playing=null;$('play').textContent='▶ Play';}else{$('play').textContent='Ⅱ Pause';playing=setInterval(()=>{const slider=$('frame-slider');slider.value=Number(slider.value)>=Number(slider.max)?slider.min:Number(slider.value)+1;draw();},90);}};
canvas.onpointerdown=e=>{drag={x:e.clientX,y:e.clientY};canvas.setPointerCapture(e.pointerId);};canvas.onpointermove=e=>{if(!drag)return;angle+=(e.clientX-drag.x)*.01;tilt+=(e.clientY-drag.y)*.01;drag={x:e.clientX,y:e.clientY};draw();};canvas.onpointerup=()=>{drag=null;};canvas.onpointercancel=()=>{drag=null;};document.querySelectorAll('[data-label]').forEach(b=>b.onclick=()=>save(b.dataset.label));
document.addEventListener('keydown',e=>{if(['INPUT','TEXTAREA','SELECT'].includes(document.activeElement.tagName))return;if(['1','2','3'].includes(e.key)){e.preventDefault();save({1:'collision',2:'noncollision',3:'ambiguous'}[e.key]);}if(e.key==='ArrowRight')move(1).catch(x=>feedback(x.message,true));if(e.key==='ArrowLeft')move(-1).catch(x=>feedback(x.message,true));});refresh(false).catch(e=>feedback(e.message,true));
