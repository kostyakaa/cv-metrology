'use strict';
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const state = {key:'',client:crypto.randomUUID(),settings:{},archive:[],sortNpz:false,profiles:[],
  view:'mosaic',result:null,loaded:{},image:null,grid:null,partGrid:null,point:null,roi:[],roiMode:false,rulerMode:false,rulerStart:null,rulerHover:null,rulers:[],rulerSerial:0,rulerBusy:false,transform:{x:0,y:0,s:1},
  yaw:.65,pitch:.8,zoom3d:1,live:{mode:'offline'},lastResult:'',lastLog:0,online:true};
const names = {mosaic:'Мозаика',scan:'Локальный скан',area:'Карта области',analysis:'Пересчёт',focus:'Проба Z'};
const operations={starting:'Подготовка сессии',connect:'Подключение GRBL',axes:'Проверка осей и привязка',survey:'Обход меток',
  plane:'Измерение плоскости',scan:'Съёмка мозаики',heights:'Съёмка и расчёт высот',auto:'Полный цикл',home:'Возврат к домашней метке',
  record:'Центрирование метки',zero:'Установка рабочего нуля',focus_z:'Моторизованная проба Z',jog:'Ручной ход',
  goto_mosaic:'Наведение по мозаике',goto_height:'Наведение по высоте',measure:'Уточнение точки',roi:'Выбор области',
  calibration_capture:'Сохранение кадра',calibration_grid:'Съёмка сетки',calibration_finish:'Расчёт калибровки',unlock:'Разблокировка GRBL'};
const nf = (v,n=2) => v == null || !Number.isFinite(Number(v)) ? '—' : Number(v).toLocaleString('ru-RU',{minimumFractionDigits:n,maximumFractionDigits:n});
const pct = v => v == null ? '—' : nf(v*100,1);
const el = (tag,text,cls) => {const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e;};
function toast(message,error=false){$('toast').textContent=message;$('toast').classList.toggle('error',error);$('toast').hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>$('toast').hidden=true,error?9000:4500);}
async function api(path,body){const options={headers:{'X-Client-ID':state.client}};if(body!==undefined){options.method='POST';options.headers['Content-Type']='application/json';options.headers['X-Operator-Key']=state.key;options.body=JSON.stringify(body);}const res=await fetch('/api/'+path,options);if(!res.ok){let e;try{e=await res.json();}catch{e={detail:res.statusText};}throw Error(Array.isArray(e.detail)?e.detail.map(x=>x.msg).join('; '):e.detail||'Ошибка запроса');}return res.json();}
const query = values => new URLSearchParams(values).toString();
const safe = fn => async (...args)=>{try{return await fn(...args);}catch(e){toast(e.message,true);}};
function dialog(id){const d=$(id);if(!d.open)d.showModal();}
all('[data-close]').forEach(b=>b.onclick=()=>$(b.dataset.close).close());
function metric(label,value,unit,note){const d=el('div',null,'metric');d.append(el('div',label,'metric-label'));const val=el('div',value,'metric-value');if(unit)val.append(el('small',unit));d.append(val,el('div',note,'metric-note'));return d;}
function table(headers,rows){const t=el('table');const head=el('thead'),tr=el('tr');headers.forEach(x=>tr.append(el('th',x)));head.append(tr);t.append(head);const body=el('tbody');rows.forEach(row=>{const tr=el('tr');row.forEach(v=>tr.append(el('td',v)));body.append(tr);});t.append(body);return t;}
function facts(entries){const d=el('div',null,'report-facts');entries.forEach(([k,v])=>{const x=el('span',k);x.append(el('b',v));d.append(x);});return d;}
function button(label,fn,cls){const b=el('button',label,cls);b.onclick=safe(fn);return b;}
function fileURL(path,download=false){return '/api/file?'+query({path,download});}
function updateMetrics(){const r=state.result,box=$('metrics');box.replaceChildren();if(state.view==='camera'){
 const t=state.live.telemetry||{};box.append(metric('Положение X',nf(t.position?.[0],3),'мм',t.coordinate_frame||'Нет связи с GRBL'),metric('Положение Y',nf(t.position?.[1],3),'мм','Координаты контроллера'),metric('Резкость',nf(t.sharpness,1),'','Дисперсия лапласиана'),metric('Метки в кадре',t.markers?.length?.toString()||'—','','Детекция ArUco'));return;}
 if(!r){box.append(metric('Покрытие','—','%','Нет открытого результата'),metric('Кадры','—','','Исходные снимки'),metric('RMS','—','мм','Контроль геометрии'),metric('p95','—','мм','Отложенные наблюдения'));return;}
 if(r.kind==='mosaic'){const v=r.validation?.edges_fused||r.validation?.markers_fused;const source=r.validation?.edges_fused?'Отложенные пары кадров':'Отложенные наблюдения меток';box.append(metric('Покрытие поля',pct(r.coverage),'%','По сохранённой мозаике'),metric('Снято кадров',nf(r.records,0),'',r.complete?'Маршрут завершён':'Маршрут не завершён'),metric('RMS совмещения',nf(v?.rms_mm,3),'мм',source),metric('p95 совмещения',nf(v?.p95_mm,3),'мм',source));}
 else if(r.kind==='area'){box.append(metric('Подтверждено',pct(r.confirmed/r.cells),'%',`${nf(r.confirmed,0)} из ${nf(r.cells,0)} ячеек`),metric('Диапазон Z',`${nf(r.minimum,1)} … ${nf(r.maximum,1)}`,'мм','Только подтверждённые ячейки'),metric('Шаг карты',nf(r.pitch,2),'мм','В координатах команд XY'),metric('Спорные ячейки',nf(r.conflict,0),'','Не используются как измеренные'));}
 else {const v=r.result||{};box.append(metric('Измерено',pct(v.measured_fraction),'%','Пиксели опорного кадра'),metric('Достроено',pct(v.filled_fraction),'%','Восстановлено по плоскостям'),metric('Нет данных',pct(v.unknown_fraction),'%','Вне измерения и достройки'),metric('Объекты',nf(v.objects?.length,0),'',v.ref_kind||'Сохранённый результат'));}
}
function updateReport(){const r=state.result,box=$('report-content'),actions=$('report-actions');box.replaceChildren();actions.replaceChildren();$('quality-note').textContent='';$('report-title').textContent='Контроль измерения';if(!r){box.append(el('p','Откройте результат из архива или выполните съёмку.'));return;}
 if(r.kind==='mosaic'){
  const rows=Object.entries(r.validation||{}).filter(([,v])=>v).map(([k,v])=>[({edges_grbl:'Пары · GRBL',edges_fused:'Пары · совмещённые',markers_grbl:'Метки · GRBL',markers_fused:'Метки · совмещённые'})[k]||k,nf(v.count,0),nf(v.rms_mm,3),nf(v.p95_mm,3)]);
  box.append(table(['Контрольная группа','Наблюдения','RMS, мм','p95, мм'],rows));box.append(facts([['Замыкание XY',r.closure?.map(v=>nf(v,3)).join(' / ')+' мм'],['Масштаб',nf(r.ppm,1)+' px/мм'],['Опорные метки',r.quality.marker_ids.join(', ')||'—']]));
  $('quality-note').textContent=(r.quality.usable?'Архив прошёл проверку привязки. Наведение требует подключения и проверки осей в текущей сессии.':'Только просмотр: '+r.quality.reasons.join('; ')+'.')+' RMS и p95 описывают внутреннюю согласованность скана, а не абсолютную точность станка.';
  if(r.stop_reason)box.append(el('p','Причина остановки: '+r.stop_reason));
  actions.append(button('Пересобрать',()=>runJob('rebuild')));
 }else if(r.kind==='area'){
  $('report-title').textContent='Достоверность карты высот';const single=r.observed-r.confirmed-r.conflict;
  box.append(table(['Состояние','Ячеек','Доля сетки'],[['Подтверждено',nf(r.confirmed,0),pct(r.confirmed/r.cells)+' %'],['Спорные',nf(r.conflict,0),pct(r.conflict/r.cells)+' %'],['Одна опора',nf(Math.max(0,single),0),pct(Math.max(0,single)/r.cells)+' %'],['Не наблюдалось',nf(r.cells-r.observed,0),pct((r.cells-r.observed)/r.cells)+' %']]));
  box.append(facts([['Отсчёт',r.meta.table_reference||'См. исходные данные'],['Порог согласия',nf(r.meta.agreement_mm,2)+' мм'],['Опорные карты',r.meta.references?.length||'—']]));
  $('quality-note').textContent='Цвет показывает высоту подтверждённых ячеек. Спорные значения, одиночные наблюдения и достройка включаются отдельными слоями. Это карта сохранённого скана; команда наведения по ней не выполняется.';
  actions.append(button('Экспорт CSV',()=>{location.href='/api/export.csv?'+query({id:r.id});}));
 }else if(r.kind==='focus'){
  const m=r.meta;box.append(facts([['Состояние',m.complete?'Завершено':'Не завершено'],['Кадров',m.samples?.length||0]]));
  box.append(table(['Z, мм','Резкость','СКО'],(m.samples||[]).map(x=>[nf(x.z,3),nf(x.score,2),nf(x.score_std,2)])));
 }else{
  const result=r.result||{};box.append(table(['Объект','Верх, мм','Медиана, мм','Максимум, мм'],(result.objects||[]).map((o,i)=>[String(i+1),nf(o.height_top,3),nf(o.height_median,3),nf(o.height_max,3)])));
  box.append(facts([['Отсчёт',result.ref_kind||'Нет расчёта'],['Доля бликов',pct(result.glare_share)+' %']]));
  (result.notes||[]).forEach(n=>box.append(el('p',n)));$('quality-note').textContent='Достроенные плоскости отделены от измеренных пикселей. Точное измерение точки доступно на локальной карте текущей аппаратной сессии.';
  if(r.kind==='scan'){actions.append(button('Пересчитать высоты',()=>runJob('analyze')),button('Собрать карту области',()=>runJob('area')));}
 }
 actions.querySelectorAll('button').forEach(b=>b.disabled=state.live.mode!=='offline');
}
async function refreshArchive(){state.archive=await api('archive');renderSources();renderArchive();}
function archiveOrder(items){
 if(!state.sortNpz)return items;
 const maps=items.filter(item=>item.kind==='area').sort((a,b)=>(b.added_at??0)-(a.added_at??0));
 return [...maps,...items.filter(item=>item.kind!=='area')];
}
function renderSources(){const select=$('source-select'),prior=select.value;select.replaceChildren();const viewKind=state.view==='mosaic'?['mosaic']:state.view==='3d'?['area']:['area','scan','analysis','focus'];const items=archiveOrder(state.archive.filter(r=>viewKind.includes(r.kind)));$('source-select').parentElement.querySelector('[data-sort-npz]').hidden=state.view!=='height'&&state.view!=='3d';items.forEach(r=>{const op=el('option',r.label);op.value=r.id;op.dataset.kind=r.kind;select.append(op);});if(items.some(x=>x.id===prior))select.value=prior;if(state.result&&items.some(x=>x.id===state.result.id))select.value=state.result.id;$('archive-count').textContent=state.archive.length;}
function renderArchive(){const q=$('archive-search').value.toLowerCase(),kind=$('archive-kind').value;const box=$('archive-list');box.replaceChildren();archiveOrder(state.archive.filter(r=>(!kind||r.kind===kind)&&r.id.toLowerCase().includes(q))).forEach(r=>{const b=button('',async()=>{await loadResult(r.id,r.kind);$('archive-dialog').close();},'archive-row');const label=el('span',r.id.split('/').filter(Boolean).slice(-2).join(' / '));label.append(el('small',r.id));b.append(label,el('span',names[r.kind]));box.append(b);});if(!box.children.length)box.append(el('p','Результаты не найдены','muted'));}
async function loadResult(id,kind){$('viewer-hint').textContent='Загрузка измерения…';const r=await api('result?'+query({id,kind}));state.result=r;state.loaded[kind==='mosaic'?'mosaic':'height']={id,kind};state.point=null;state.roi=[];state.roiMode=false;resetRuler();$('roi-controls').hidden=true;$('roi-info').textContent='';state.grid=null;state.partGrid=null;$('layer-part-only').checked=false;state.image=null;
 if(kind==='area'){state.grid=await api('grid?'+query({id}));makeGridImage();}
 else if(r.image){state.image=await new Promise((resolve,reject)=>{const img=new Image();img.onload=()=>resolve(img);img.onerror=()=>reject(Error('Не удалось загрузить изображение'));img.src=fileURL(r.image);});}
 const openIn3D=kind==='area'&&state.view==='3d';
 const target=kind==='mosaic'?'mosaic':openIn3D?'3d':'height';state.view=target;
 $('page-title').textContent=kind==='mosaic'?'Поле измерения':kind==='area'?'Карта высот':kind==='focus'?'Проба по Z':'Локальное измерение';$('source-label').textContent=id;
 $('download').disabled=false;setViewUI();renderSources();updateMetrics();updateReport();renderPoint();fit();updateControls();
}
function updateCloudControls(){
 const partToggle=$('layer-part-only');
 const cloud=state.view==='3d'&&!!state.grid;
 const part=cloud&&partToggle.checked&&!!state.partGrid;
 const grid=part?state.partGrid:state.grid;
 partToggle.parentElement.hidden=!cloud;
 $('knn-control').hidden=!cloud||!state.grid?.state_3d;
 $('local-filter-control').hidden=!cloud||!state.grid?.local_outliers;
 $('floor-ambiguous-legend').hidden=!grid?.ambiguous_floor;
}
async function setView(view){if(view===state.view)return;state.view=view;setViewUI();renderSources();if(view==='camera'){updateMetrics();draw();return;}
 const match=view==='mosaic'?state.result?.kind==='mosaic':view==='3d'?state.result?.kind==='area':state.result?.kind!=='mosaic';
 if(!match||!state.result){const saved=state.loaded[view==='mosaic'?'mosaic':'height'];const item=saved&&state.archive.find(x=>x.id===saved.id&&(view!=='3d'||x.kind==='area'))||state.archive.find(x=>view==='mosaic'?x.kind==='mosaic':x.kind==='area');if(item)await loadResult(item.id,item.kind);else{state.image=null;state.grid=null;draw();}}
 updateMetrics();setViewUI();fit();updateControls();}
function setViewUI(){renderRulers();all('[data-view]').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.view===state.view)));$('layer-bar').hidden=!state.grid||state.view==='camera'||state.view==='mosaic';updateCloudControls();$('live-calibration').hidden=state.live.mode!=='calibration';$('live').hidden=state.view!=='camera'||!['hardware','calibration'].includes(state.live.mode);$('canvas').hidden=state.view==='camera';$('viewer-hint').textContent=state.view==='3d'?'Клик — координаты · перетаскивание — вращение · колесо — масштаб':state.view==='camera'?'Живое изображение камеры · JPEG используется только для предпросмотра':'Клик — координаты · перетаскивание — панорама · колесо — масштаб';}
const canvas=$('canvas'),ctx=canvas.getContext('2d');
let cloudPoints=[];
function drawPointMarker(x,y){
 ctx.strokeStyle='#e2eeeb';ctx.lineWidth=1;ctx.beginPath();
 ctx.moveTo(x-12,y);ctx.lineTo(x+12,y);ctx.moveTo(x,y-12);ctx.lineTo(x,y+12);
 ctx.stroke();ctx.strokeRect(x-5,y-5,10,10);
}
function resize(){const rect=$('canvas-wrap').getBoundingClientRect();canvas.width=Math.round(rect.width*devicePixelRatio);canvas.height=Math.round(rect.height*devicePixelRatio);ctx.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);draw();}
function dimensions(){return [canvas.width/devicePixelRatio,canvas.height/devicePixelRatio];}
function fit(){const [w,h]=dimensions();if(state.image){const s=Math.min((w-48)/state.image.width,(h-48)/state.image.height);state.transform={x:(w-state.image.width*s)/2,y:(h-state.image.height*s)/2,s};}state.zoom3d=1;draw();}
function draw(){const [w,h]=dimensions();ctx.clearRect(0,0,w,h);$('view-scale').hidden=true;const empty=state.view==='camera'?!['hardware','calibration'].includes(state.live.mode):!state.image;
 $('empty').hidden=!empty;$('empty-title').textContent=state.view==='camera'?'Камера не открыта':'Измерение не выбрано';$('empty-text').textContent=state.view==='camera'?'Откройте камеру для работы со стендом. Архив доступен без подключения оборудования.':'Откройте сохранённый скан или выполните съёмку на установке.';
 if(state.view==='camera'||empty)return;if(state.view==='3d'&&state.grid){draw3D(w,h);return;}const {x,y,s}=state.transform;ctx.imageSmoothingEnabled=state.result?.kind!=='area'&&s<1;ctx.drawImage(state.image,x,y,state.image.width*s,state.image.height*s);
 if(state.point?.pixel){const [u,v]=state.point.pixel;drawPointMarker(x+u*s,y+v*s);}
 if(state.roi.length){ctx.strokeStyle='#d9ba81';ctx.lineWidth=1.5;const a=state.roi[0],b=state.roi[1];if(state.roiMode==='outline'){ctx.beginPath();state.roi.forEach((p,i)=>i?ctx.lineTo(x+p[0]*s,y+p[1]*s):ctx.moveTo(x+p[0]*s,y+p[1]*s));ctx.stroke();}else if(b)ctx.strokeRect(x+a[0]*s,y+a[1]*s,(b[0]-a[0])*s,(b[1]-a[1])*s);else{ctx.beginPath();ctx.arc(x+a[0]*s,y+a[1]*s,5,0,Math.PI*2);ctx.stroke();}}
 drawRulers();
 $('zoom-label').textContent=nf(s*100,0)+'%';const ppm=state.result?.kind==='mosaic'?state.result.ppm:state.result?.kind==='area'?1/state.grid.pitch:null;if(ppm){const target=100/(ppm*s),power=10**Math.floor(Math.log10(target)),mm=power*([1,2,5].filter(v=>v<=target/power).pop()||1);$('view-scale').hidden=false;$('view-scale').textContent=nf(mm,Math.max(0,-Math.floor(Math.log10(mm))))+' мм';$('view-scale').style.width=(mm*ppm*s)+'px';}}
function heightColor(z,low=state.result.minimum,high=state.result.maximum){low??=-15;high??=30;let t=(z-low)/Math.max(.01,high-low);t=Math.max(0,Math.min(1,t));const a=t<.5?[69,126,142]:[202,207,193],b=t<.5?[202,207,193]:[215,151,80],f=t<.5?t*2:(t-.5)*2;return a.map((v,i)=>Math.round(v+(b[i]-v)*f));}
function makeGridImage(){const g=state.grid;if(!g)return;const h=g.z.length,w=g.z[0].length,c=document.createElement('canvas');c.width=w;c.height=h;const cx=c.getContext('2d'),img=cx.createImageData(w,h);for(let y=0;y<h;y++)for(let x=0;x<w;x++){const st=g.state[y][x],z=g.z[y][x];let color=[24,28,31];if(st===4&&$('layer-confirmed').checked)color=g.ambiguous_floor?.[y][x]?[211,154,82]:heightColor(z);else if(st===3&&$('layer-filled').checked)color=(x+y)%3===0?[157,170,176]:[66,78,85];else if(st===2&&$('layer-uncertain').checked)color=[169,121,66];else if(st===1&&$('layer-uncertain').checked)color=[109,117,126];const i=(y*w+x)*4;img.data.set([...color,255],i);}cx.putImageData(img,0,0);state.image=c;}
function draw3D(w,h){
 const raw=state.grid,clean=$('layer-part-only').checked?state.partGrid:null,filtered=$('layer-knn').checked;
 const localFiltered=$('layer-local-filter').checked&&Array.isArray(raw.local_outliers);
 const outliers=new Set(localFiltered?raw.local_outliers:[]);
 const limits=localFiltered?(filtered?raw.limits_3d_combined:raw.limits_3d_local):(filtered?raw.limits_3d:null);
 const [sceneLow,sceneHigh]=limits??[state.result.minimum,state.result.maximum];
 const [low,high]=clean?.limits_3d??[sceneLow,sceneHigh];
 const layers=(filtered?raw.state_3d:null)??raw.state,rows=raw.z.length,cols=raw.z[0].length;
 const cx=(cols-1)/2,cy=(rows-1)/2;
 const cos=Math.cos(state.yaw),sin=Math.sin(state.yaw),cp=Math.cos(state.pitch),sp=Math.sin(state.pitch);
 const span=Math.max(cols*raw.pitch,rows*raw.pitch,(sceneHigh??0)-(sceneLow??0),1);
 const scale=Math.min(w,h)*.72/span*state.zoom3d;
 const project=(x,y,z)=>{
  const yy=x*sin+y*cos;
  return [w/2+(x*cos-y*sin)*scale,h*.53+(yy*cp-z*sp)*scale,yy*sp+z*cp];
 };
 const xEdge=cx*raw.pitch,yEdge=cy*raw.pitch;
 const line=(from,to)=>{
  const a=project(...from),b=project(...to);
  ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();
  return b;
 };
 ctx.strokeStyle='#394148';ctx.lineWidth=1;ctx.font='12px Consolas,monospace';
 for(let i=0;i<=4;i++){
  const x=(i/2-1)*xEdge,y=(i/2-1)*yEdge;
  line([x,-yEdge,0],[x,yEdge,0]);
  line([-xEdge,y,0],[xEdge,y,0]);
 }
 const measured=$('layer-confirmed').checked;
 const filled=$('layer-filled').checked,uncertain=$('layer-uncertain').checked;
 const [a,b,c]=clean?.part?.floor_plane??[];
 const [refX,refY]=state.result.meta?.ref_position??[],[areaX,areaY]=state.result.meta?.area_mm??[];
 const floorCutoff=Math.max(clean?.part?.floor_band_mm??0,clean?.part?.floor_cutoff_mm??0);
 const stride=Math.max(1,Math.ceil(Math.sqrt(rows*cols/16000))),points=[];
 const size=Math.max(1.5,Math.min(6,raw.pitch*stride*scale*.85));
 for(let y=0;y<rows;y+=stride)for(let x=0;x<cols;x+=stride){
  if(outliers.has(y*cols+x))continue;
  const ambiguous=(clean??raw).ambiguous_floor?.[y][x];
  const st=ambiguous?4:layers[y][x];
  if(!(st===4&&measured||st===3&&filled||(st===1||st===2)&&uncertain))continue;
  const z=st===3?raw.model[y][x]:raw.z[y][x];
  if(!Number.isFinite(z))continue;
  if(clean){
   if(st===4&&clean.state[y][x]!==4)continue;
   if(st!==4&&c!=null){
    const dx=raw.origin[0]+x*raw.pitch-refX,dy=raw.origin[1]+y*raw.pitch-refY;
    if(Math.abs(dx)>areaX/2||Math.abs(dy)>areaY/2||z-(a*dx+b*dy+c)<=floorCutoff)continue;
   }
  }
  const p=project((x-cx)*raw.pitch,(y-cy)*raw.pitch,z);
  const color=st===4?(ambiguous?'#d39a52':'rgb('+heightColor(z,low,high).join(',')+')'):st===3?'#91a1aa':st===2?'#a97942':'#6d757e';
  points.push({p,color,x,y,size});
 }
 points.sort((a,b)=>a.p[2]-b.p[2]);
 cloudPoints=points;
 for(const {p,color} of points){
  ctx.fillStyle=color;
  ctx.fillRect(p[0]-size/2,p[1]-size/2,size,size);
 }
 ctx.fillStyle='#b1b7bd';
 ctx.strokeStyle='#778087';
 const zero=[-xEdge,-yEdge,0];
 const axes=[[[xEdge,-yEdge,0],'X, мм'],[[-xEdge,yEdge,0],'Y, мм'],
  [[-xEdge,-yEdge,Math.max(sceneHigh??0,span*.16)],'Z, мм']];
 for(const [end,label] of axes){const [x,y]=line(zero,end);ctx.fillText(label,x+5,y-3);}
 const selected=state.point?.pixel;
 if(selected){
  const point=points.find(({x,y})=>x===selected[0]&&y===selected[1]);
  if(point)drawPointMarker(point.p[0],point.p[1]);
 }
 ctx.fillText('Z: '+nf(low,1)+' … '+nf(high,1)+' мм',16,24);ctx.fillStyle='#929ba4';ctx.fillText('Масштаб X : Y : Z = 1 : 1 : 1',16,h-16);$('zoom-label').textContent=nf(state.zoom3d*100,0)+'%';
}
function pickCloudPoint(x,y){
 let best=null,nearest=Infinity;
 for(let i=cloudPoints.length-1;i>=0;i--){
  const point=cloudPoints[i],distance=Math.hypot(point.p[0]-x,point.p[1]-y);
  if(distance<=Math.max(7,point.size)&&distance<nearest){
   best=point;nearest=distance;
  }
 }
 return best;
}
function zoom(factor,point){if(state.view==='3d'){state.zoom3d=Math.max(.3,Math.min(8,state.zoom3d*factor));draw();return;}const [w,h]=dimensions(),p=point||[w/2,h/2],t=state.transform,s=Math.max(.02,Math.min(40,t.s*factor)),ratio=s/t.s;t.x=p[0]-(p[0]-t.x)*ratio;t.y=p[1]-(p[1]-t.y)*ratio;t.s=s;draw();}
let drag=null;canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);drag={x:e.offsetX,y:e.offsetY,startX:e.offsetX,startY:e.offsetY,moved:false};});canvas.addEventListener('pointermove',e=>{if(state.rulerMode&&state.rulerStart&&state.view==='mosaic'){const t=state.transform;state.rulerHover=[Math.floor((e.offsetX-t.x)/t.s),Math.floor((e.offsetY-t.y)/t.s)];draw();}if(!drag)return;const dx=e.offsetX-drag.x,dy=e.offsetY-drag.y;if(Math.hypot(e.offsetX-drag.startX,e.offsetY-drag.startY)>4)drag.moved=true;if(drag.moved){if(state.view==='3d'){state.yaw+=dx*.008;state.pitch=Math.max(.05,Math.min(Math.PI/2,state.pitch+dy*.008));}else{state.transform.x+=dx;state.transform.y+=dy;}draw();}drag.x=e.offsetX;drag.y=e.offsetY;});
canvas.addEventListener('pointerup',safe(async e=>{
 const d=drag;drag=null;
 if(!d||d.moved||!state.image)return;
 if(state.view==='3d'){
  const point=pickCloudPoint(e.offsetX,e.offsetY);
  if(point)await selectPoint(point.x,point.y);
  return;
 }
 const t=state.transform,x=Math.floor((e.offsetX-t.x)/t.s),y=Math.floor((e.offsetY-t.y)/t.s);
 if(x<0||y<0||x>=state.image.width||y>=state.image.height)return;
 if(state.rulerMode&&state.view==='mosaic')await rulerPoint(x,y);else await selectPoint(x,y);
}));
canvas.addEventListener('pointercancel',()=>drag=null);canvas.addEventListener('wheel',e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.0015),[e.offsetX,e.offsetY]);},{passive:false});canvas.addEventListener('keydown',e=>{if(e.key==='+'||e.key==='=')zoom(1.2);if(e.key==='-')zoom(1/1.2);if(e.key==='0')fit();});
async function selectPoint(x,y){const r=state.result;if(!r)return;if(r.kind==='mosaic'||r.kind==='area'){const point=await api('point?'+query({id:r.id,kind:r.kind,x,y}));if(state.result!==r)return;state.point=point;if(state.roiMode&&r.kind==='mosaic'){state.roi.push([x,y]);if(state.roiMode==='outline'){$('roi-info').textContent='Вершин: '+state.roi.length+'. Добавьте вершины и завершите контур';$('roi-finish').disabled=state.roi.length<3;renderPoint();draw();return;}if(state.roi.length===2){state.roiMode=false;const [a,b]=state.roi,area=[Math.abs(a[0]-b[0])/r.ppm,Math.abs(a[1]-b[1])/r.ppm];if(Math.min(...area)<1){state.roi=[];throw Error('Минимальная область — 1 × 1 мм');}const center=[Math.round((a[0]+b[0])/2),Math.round((a[1]+b[1])/2)];state.point=await api('point?'+query({id:r.id,kind:r.kind,x:center[0],y:center[1]}));state.selectedArea=area;$('roi-info').textContent=area.map(v=>nf(v,1)).join(' × ')+' мм. Выбрана точка центра. Наведите камеру перед сканом.';if(state.live.mode==='hardware'&&state.live.owner)await command({action:'roi',area});}else $('roi-info').textContent='Выберите противоположный угол области';}}
 else if(r.kind==='scan'&&state.live.mode==='hardware'&&state.live.owner&&state.live.local_scan===r.id){await command({action:'measure',pixel:[x,y]});return;}
 else{toast('Для точного клика откройте карту области или локальный скан текущей аппаратной сессии');return;}renderPoint();draw();}
function renderPoint(){const p=state.point,box=$('point-values');box.replaceChildren();const vals=[['X',p?.xy?.[0]??p?.machine_xy?.[0]],['Y',p?.xy?.[1]??p?.machine_xy?.[1]],['Z',p?.height??p?.h]];vals.forEach(([k,v])=>{const d=el('div'),dd=el('dd',nf(v,3)+' ');dd.append(el('small','мм'));d.append(el('dt',k),dd);box.append(d);});$('point-hint').textContent=p?(state.result?.kind==='mosaic'?'Координаты на плоскости мозаики':'Координаты выбранной ячейки'):'Выберите точку на изображении';let text='';if(p?.state)text=({confirmed:'Подтверждено несколькими опорами',filled:'Достройка по модели, не измерение',conflict:'Опоры расходятся',single:'Одно наблюдение',unknown:'Нет данных'})[p.state]+(p.spread!=null?' · размах '+nf(p.spread,3)+' мм':'');if(p?.sigma!=null)text='СКО '+nf(p.sigma,3)+' мм · корреляция '+nf(p.score,3)+(p.reliable?' · надёжный замер':' · ненадёжный замер');if(p?.command_xy)text='Команда от дома: X '+nf(p.command_xy[0],3)+' / Y '+nf(p.command_xy[1],3)+' мм';if(p?.error)text=p.error;$('point-status').textContent=text;updateControls();}
async function command(payload){await api('command',payload);state.live.busy=payload.action;updateControls();}
async function runJob(action){if(!state.result)throw Error('Выберите результат');await api('job',{action,id:state.result.id,settings:state.settings});toast('Расчёт запущен. Ход работы — в журнале.');}
function updateControls(){const s=state.live,owner=s.owner&&state.online,ready=owner&&s.mode==='hardware'&&!s.busy&&!s.prompt;all('[data-action]').forEach(b=>{b.disabled=b.dataset.action.startsWith('calibration_')?!(owner&&s.mode==='calibration'&&!s.busy&&!s.prompt):!ready;});all('[data-jog]').forEach(b=>b.disabled=!ready||!s.telemetry?.grbl);$('stop').disabled=!owner||s.mode==='offline';$('session-start').disabled=!state.key||state.demo||s.mode!=='offline';$('session-close').hidden=s.mode==='offline'||s.mode==='job';$('session-close').disabled=!owner;$('calibration-start').disabled=!state.key||state.demo||s.mode!=='offline';$('preflight').disabled=s.mode!=='offline';$('goto').disabled=!(ready&&state.point&&(state.result?.kind==='mosaic'&&state.result.quality.usable||state.point.reliable));$('roi').disabled=state.result?.kind!=='mosaic'||state.view!=='mosaic'||!!s.busy;$('settings-form').querySelector('[type=submit]').disabled=s.mode!=='offline';$('report-actions').querySelectorAll('button').forEach(b=>b.disabled=s.mode!=='offline'&&b.textContent!=='Экспорт CSV');$('source-load').disabled=!$('source-select').value;}
let pollBusy=false;async function poll(){if(pollBusy)return;pollBusy=true;try{const s=await api('state');state.live=s;state.online=true;$('network-alert').hidden=true;const t=s.telemetry||{};
 $('connection').textContent=s.mode==='hardware'?(t.grbl?'GRBL · '+t.grbl:'Камера открыта'):s.mode==='calibration'?'Калибровка камеры':s.mode==='job'?'Архивный расчёт':'Архивный просмотр';$('connection-dot').classList.toggle('live',s.mode==='hardware');$('footer-state').textContent=s.owner?'Эта вкладка управляет сессией':s.mode==='offline'?'Без подключения к оборудованию':'Сессия другой вкладки';
 $('position-x').textContent=nf(t.position?.[0],3);$('position-y').textContent=nf(t.position?.[1],3);$('position-frame').textContent=t.coordinate_frame||'Нет связи';$('camera-size').textContent=t.size?.join(' × ')||'—';$('camera-focus').textContent=t.focus??'—';$('camera-sharpness').textContent=nf(t.sharpness,1);$('camera-markers').textContent=t.markers?.map(x=>'ID'+x).join(', ')||'—';$('grbl-check').textContent=t.grbl?'✓':'—';$('axes-check').textContent=t.axes?'✓':'—';$('live-note').textContent=s.frame_age==null?'Показания появятся после открытия камеры':s.frame_age>3?'Кадр не обновлялся '+nf(s.frame_age,0)+' с':'Предпросмотр обновляется';
 $('operation').hidden=!s.busy;$('operation-name').textContent=operations[s.busy]||(s.mode==='job'?'Пересчёт сохранённого скана':s.busy||'');if(s.progress){$('progress').value=s.progress.current;$('progress').max=s.progress.total;$('progress-label').textContent=pct(s.progress.current/s.progress.total)+'%';}else{$('progress').removeAttribute('value');$('progress-label').textContent='';}
 if(s.prompt&&s.owner){showPrompt(s.prompt);}else if($('confirm-dialog').open)$('confirm-dialog').close();
 const logs=s.logs.filter(x=>x.seq>state.lastLog);if(logs.length){const box=$('journal-lines'),bottom=box.scrollTop+box.clientHeight>=box.scrollHeight-20;logs.forEach(x=>{const d=el('div',null,'log-line'+(x.level==='error'?' log-error':''));d.append(el('span',x.time,'log-time'),el('span',x.message));box.append(d);if(x.level==='error')toast(x.message,true);state.lastLog=x.seq;});while(box.children.length>200)box.firstChild.remove();if(bottom)box.scrollTop=box.scrollHeight;$('log-count').textContent=state.lastLog;}
 if(s.result&&JSON.stringify(s.result)!==state.lastResult){state.lastResult=JSON.stringify(s.result);await refreshArchive();await loadResult(s.result.id,s.result.kind);}
 if(s.measurement&&JSON.stringify(s.measurement)!==state.lastMeasurement){state.lastMeasurement=JSON.stringify(s.measurement);state.point={...s.measurement,pixel:s.measurement.x};renderPoint();draw();}
 if(s.calibration){const c=s.calibration;$('calibration-state').textContent=`Кадров: ${c.frames} · станком: ${c.machine_frames} · углов: ${c.corners} · покрытие: ${c.coverage}/${c.cells}`;$('capture-state').textContent=$('calibration-state').textContent;}
 if(['hardware','calibration'].includes(s.mode)&&!$('live').getAttribute('src'))$('live').src='/api/video';if(!['hardware','calibration'].includes(s.mode))$('live').removeAttribute('src');setViewUI();if(state.view==='camera'){updateMetrics();draw();}updateControls();
 }catch(e){state.online=false;$('network-alert').hidden=false;updateControls();}finally{pollBusy=false;}}
function showPrompt(prompt){if($('confirm-dialog').dataset.prompt===prompt.id&&$('confirm-dialog').open)return;$('confirm-dialog').dataset.prompt=prompt.id;$('confirm-title').textContent=prompt.kind==='direction'?'Выберите направление':'Проверьте маршрут';$('confirm-message').textContent=prompt.message;const box=$('confirm-answers');box.replaceChildren();const send=async value=>{await api('answer',{id:prompt.id,value});$('confirm-dialog').close();};if(prompt.kind==='direction'){[['x-','−X'],['x+','+X'],['y-','−Y'],['y+','+Y']].forEach(([v,l])=>box.append(button(l,()=>send(v))));}else box.append(button('Подтвердить',()=>send('yes'),'primary'));box.append(button('Отменить',()=>send('no')));dialog('confirm-dialog');}
$('confirm-dialog').addEventListener('cancel',safe(async e=>{e.preventDefault();if(state.live.prompt)await api('answer',{id:state.live.prompt.id,value:'no'});$('confirm-dialog').close();}));
function fillSettings(){const form=$('settings-form');for(const [k,v]of Object.entries(state.settings)){const input=form.elements.namedItem(k);if(input){if(input.type==='checkbox')input.checked=v;else input.value=v??'';}}form.elements.area_x.value=state.settings.area_mm?.[0]??'';form.elements.area_y.value=state.settings.area_mm?.[1]??'';form.elements.z_low.value=state.settings.z_limits?.[0]??'';form.elements.z_high.value=state.settings.z_limits?.[1]??'';}
function settingsSummary(){$('setup-name').textContent=state.settings.camera+' / '+state.settings.port;const p=state.profiles.find(p=>p.id===state.settings.profile);$('setup-profile').textContent=p?`${p.size?.join(' × ')} · фокус ${p.mode?.focus} · ${p.model}`:state.settings.profile;}
$('settings-form').onsubmit=async e=>{e.preventDefault();try{const fd=new FormData(e.target),s={...state.settings};for(const key of Object.keys(s)){if(!e.target.elements.namedItem(key))continue;if(key==='capture_only')s[key]=fd.has(key);else if(['camera','port','profile'].includes(key))s[key]=fd.get(key);else s[key]=fd.get(key)===''?null:Number(fd.get(key));}const pair=(a,b)=>{const x=fd.get(a),y=fd.get(b);if((x==='')!==(y===''))throw Error('Заполните оба значения диапазона');return x===''?null:[Number(x),Number(y)];};s.area_mm=pair('area_x','area_y');s.z_limits=pair('z_low','z_high');await api('settings',s);state.settings=s;settingsSummary();$('settings-dialog').close();toast('Параметры сохранены');}catch(e){$('settings-error').textContent=e.message;}};
function profileReport(){const p=state.profiles.find(p=>p.id===state.settings.profile),box=$('calibration-profile');box.replaceChildren();if(!p)return;box.append(facts([['Модель',p.model],['RMS',nf(p.rms,4)+' px'],['Фокус',p.mode?.focus],['Достоверность',p.reliable?'Проверка пройдена':'Не использовать']]));const m=p.machine||{};box.append(table(['Геометрия','Значение'],[['Масштаб X, мм/командный мм',nf(m.real_per_cmd_x,6)],['Масштаб Y, мм/командный мм',nf(m.real_per_cmd_y,6)],['Угол осей, °',nf(m.axes_angle_deg,4)],['RMS хода, мм',nf(m.residual_rms_mm,4)]]));const values=p.per_view_rms||[],chart=$('calibration-chart');chart.replaceChildren();if(values.length){const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');svg.setAttribute('viewBox','0 0 680 140');const max=Math.max(...values)*1.2;[0,.5,1].forEach(v=>{const l=document.createElementNS(ns,'line');l.setAttribute('x1','40');l.setAttribute('x2','670');l.setAttribute('y1',String(112-v*96));l.setAttribute('y2',String(112-v*96));l.setAttribute('stroke','#35393e');svg.append(l);const t=document.createElementNS(ns,'text');t.setAttribute('x','0');t.setAttribute('y',String(116-v*96));t.setAttribute('fill','#929ba4');t.setAttribute('font-size','12');t.textContent=nf(max*v,2);svg.append(t);});const path=document.createElementNS(ns,'path');path.setAttribute('d',values.map((v,i)=>`${i?'L':'M'}${40+i/(values.length-1)*620},${112-v/max*96}`).join(' '));path.setAttribute('fill','none');path.setAttribute('stroke','#b7d4d0');path.setAttribute('stroke-width','2');svg.append(path);chart.append(svg,el('p','Ошибка репроекции по кадрам · px','small muted'));}}
all('[data-view]').forEach(b=>b.onclick=safe(()=>setView(b.dataset.view)));
all('[data-action]').forEach(b=>b.onclick=safe(()=>command({action:b.dataset.action})));
all('[data-jog]').forEach(b=>b.onclick=safe(()=>command({action:'jog',direction:b.dataset.jog,step:Number(document.querySelector('[name=step]:checked').value)})));
$('session-start').onclick=safe(async()=>{await api('start',{mode:'hardware',settings:state.settings});await setView('camera');toast('Открывается камера. Подключение GRBL выполняется отдельно.');});
$('session-close').onclick=safe(()=>api('stop?disconnect=true',{}));$('stop').onclick=safe(()=>api('stop',{}));
$('settings-open').onclick=()=>{fillSettings();$('settings-error').textContent='';dialog('settings-dialog');};
$('archive-open').onclick=$('empty-archive').onclick=()=>{renderArchive();dialog('archive-dialog');};$('archive-search').oninput=renderArchive;$('archive-kind').onchange=renderArchive;
all('[data-sort-npz]').forEach(control=>control.onclick=safe(async()=>{
 const enabled=!state.sortNpz;
 if(enabled)state.archive=await api('archive');
 state.sortNpz=enabled;
 all('[data-sort-npz]').forEach(b=>b.setAttribute('aria-pressed',String(enabled)));
 renderSources();
 renderArchive();
 updateControls();
}));
$('refresh-archive').onclick=safe(async()=>{await refreshArchive();toast('Архив обновлён');});
$('source-load').onclick=safe(async()=>{const op=$('source-select').selectedOptions[0];if(op)await loadResult(op.value,op.dataset.kind);});
$('source-select').onchange=updateControls;
$('fit').onclick=fit;$('zoom-in').onclick=()=>zoom(1.25);$('zoom-out').onclick=()=>zoom(.8);
$('clear-point').onclick=()=>{$('roi-controls').hidden=true;state.point=null;state.roi=[];state.roiMode=false;$('roi-info').textContent='';renderPoint();draw();};
$('roi').onclick=()=>{state.rulerMode=false;state.rulerStart=null;state.rulerHover=null;renderRulers();state.roi=[];state.roiMode=$('roi-method').value;$('roi-controls').hidden=state.roiMode!=='outline';$('roi-finish').disabled=true;$('roi-info').textContent=state.roiMode==='outline'?'Выбирайте вершины контура на мозаике':'Выберите первый угол области на мозаике';draw();};
$('goto').onclick=safe(async()=>{if(state.result.kind==='mosaic')await command({action:'goto_mosaic',id:state.result.id,pixel:state.point.pixel});else await command({action:'goto_height'});});
$('download').onclick=()=>{if(!state.result)return;location.href=fileURL(state.result.kind==='area'?state.result.id:state.result.report||state.result.id+'/focus.json',true);};
$('layer-knn').onchange=draw;
$('layer-local-filter').onchange=draw;
$('layer-part-only').onchange=safe(async()=>{
 const filter=$('layer-part-only'),result=state.result;
 if(filter.checked&&!state.partGrid){
  filter.disabled=true;
  try{
   const grid=await api('grid?'+query({id:result.id,part_only:true}));
   if(state.result===result)state.partGrid=grid;
  }catch(error){
   if(state.result===result)filter.checked=false;
   throw error;
  }finally{
   filter.disabled=false;
  }
 }
 updateCloudControls();
 draw();
});
['layer-confirmed','layer-uncertain','layer-filled'].forEach(id=>$(id).onchange=()=>{makeGridImage();draw();});
$('view-top').onclick=()=>{state.pitch=Math.PI/2;state.yaw=0;draw();};$('view-side').onclick=()=>{state.pitch=.001;state.yaw=0;draw();};$('view-volume').onclick=()=>{state.pitch=.8;state.yaw=.65;draw();};
$('preflight').onclick=safe(()=>api('job',{action:'preflight',id:state.settings.profile,settings:state.settings}));
$('calibration-open').onclick=()=>{profileReport();dialog('calibration-dialog');};
$('calibration-start').onclick=safe(async()=>{const focus=Number($('calibration-focus').value),square=$('calibration-square').value;await api('start',{mode:'calibration',settings:{...state.settings,focus,square_mm:square===''?null:Number(square)}});$('calibration-dialog').close();await setView('camera');toast('Калибровка открывается. Кнопки съёмки находятся над изображением.');});
new ResizeObserver(resize).observe($('canvas-wrap'));
window.addEventListener('keydown',safe(async e=>{if(e.key==='Escape'&&state.rulerMode){state.rulerMode=false;state.rulerStart=null;state.rulerHover=null;renderRulers();draw();return;}if(e.key==='Escape'&&state.live.owner&&state.live.busy&&!$('confirm-dialog').open)await api('stop',{});}));
async function init(){
 const b=await api('bootstrap');state.key=b.key;state.settings=b.settings;state.archive=b.archive;state.profiles=b.profiles;state.demo=b.demo_only;
 const select=$('profile-select');b.profiles.forEach(p=>{const op=el('option',p.id.split('/').pop()+(p.reliable?'':' · недостоверный'));op.value=p.id;op.disabled=!p.reliable;select.append(op);});
 settingsSummary();renderSources();renderArchive();updateMetrics();
 const area=new URLSearchParams(location.search).get('area');
 const requested=state.archive.find(r=>r.kind==='area'&&r.id===area);
 const first=requested||state.archive.find(r=>r.kind==='mosaic'&&r.id.endsWith('/fused'))||state.archive[0];
 if(first)await loadResult(first.id,first.kind);else draw();
 if(area&&!requested)toast('Карта по ссылке не найдена',true);
 await poll();setInterval(poll,700);setInterval(()=>api('heartbeat',{}).catch(()=>{}),2000);
}
updateControls();
safe(init)();

$('roi-undo').onclick=()=>{state.roi.pop();$('roi-finish').disabled=state.roi.length<3;$('roi-info').textContent='Вершин: '+state.roi.length;draw();};
$('roi-finish').onclick=safe(async()=>{if(state.roi.length<3)return;const lo=[Math.min(...state.roi.map(p=>p[0])),Math.min(...state.roi.map(p=>p[1]))],hi=[Math.max(...state.roi.map(p=>p[0])),Math.max(...state.roi.map(p=>p[1]))],r=state.result,area=hi.map((v,i)=>(v-lo[i])/r.ppm);if(Math.min(...area)<1)throw Error('Минимальная область — 1 × 1 мм');const center=lo.map((v,i)=>Math.round((v+hi[i])/2));state.point=await api('point?'+query({id:r.id,kind:r.kind,x:center[0],y:center[1]}));state.roi=[lo,hi];state.roiMode=false;state.selectedArea=area;$('roi-controls').hidden=true;$('roi-info').textContent='Рамка контура: '+area.map(v=>nf(v,1)).join(' × ')+' мм. Наведите камеру в выбранный центр перед сканом.';if(state.live.mode==='hardware'&&state.live.owner)await command({action:'roi',area});renderPoint();draw();});


// Rulers use source-image pixels and physical plane XY; zoom changes only drawing.
function resetRuler(){state.rulers=[];state.rulerStart=null;state.rulerHover=null;state.rulerMode=false;state.rulerSerial=0;renderRulers();}
function renderRulers(){
 $('ruler-panel').hidden=state.view!=='mosaic'||state.result?.kind!=='mosaic';
 $('ruler-toggle').setAttribute('aria-pressed',String(state.rulerMode));
 $('ruler-toggle').textContent=state.rulerMode?'Завершить замеры':'Линейка';
 $('ruler-clear').disabled=!state.rulers.length&&!state.rulerStart;
 $('ruler-hint').textContent=state.rulerMode?(state.rulerStart?'Выберите вторую точку · Esc — выход':'Выберите первую точку · Esc — выход'):'Расстояние между двумя точками';
 const list=$('ruler-list');list.replaceChildren();
 for(const r of state.rulers){const row=el('div',null,'ruler-row'),value=el('span',r.label+'  '+nf(r.distance_mm,3)+' мм','mono');
 value.title='A: '+r.first.xy.map(v=>nf(v,3)).join(' / ')+' мм; B: '+r.second.xy.map(v=>nf(v,3)).join(' / ')+' мм; шаг пикселя '+nf(r.pixel_mm,4)+' мм';
 const delta=el('span','ΔX '+nf(r.dx_mm,3)+' · ΔY '+nf(r.dy_mm,3)+' мм','small muted');
 const remove=button('Удалить',()=>{state.rulers=state.rulers.filter(x=>x!==r);renderRulers();draw();},'text-button');remove.setAttribute('aria-label','Удалить замер '+r.label);row.append(value,delta,remove);list.append(row);}
}
async function rulerPoint(x,y){
 if(state.rulerBusy)return;
 state.rulerBusy=true;const source=state.result,first=state.rulerStart;
 try{
  if(!first){const p=await api('point?'+query({id:source.id,kind:'mosaic',x,y}));if(state.result===source&&state.rulerMode){state.rulerStart=p.pixel;state.rulerHover=null;}}
  else {const r=await api('measure?'+query({id:source.id,x1:first[0],y1:first[1],x2:x,y2:y}));if(state.result===source&&state.rulerMode&&state.rulerStart===first){r.label='L'+(++state.rulerSerial);state.rulers.push(r);state.rulerStart=null;state.rulerHover=null;}}
 }finally{state.rulerBusy=false;renderRulers();draw();}
}
function drawRulers(){
 if(state.view!=='mosaic')return;
 const t=state.transform,project=p=>[t.x+p[0]*t.s,t.y+p[1]*t.s];
 const segment=(a,b,label,preview=false)=>{a=project(a);b=project(b);ctx.save();ctx.strokeStyle='#b7d4d0';ctx.fillStyle='#b7d4d0';ctx.lineWidth=1.5;ctx.setLineDash(preview?[5,4]:[]);ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();ctx.setLineDash([]);for(const p of [a,b]){ctx.beginPath();ctx.arc(...p,4,0,2*Math.PI);ctx.fill();}if(label){ctx.font='12px Consolas,monospace';const width=ctx.measureText(label).width,px=Math.max(4,Math.min((a[0]+b[0])/2-width/2,dimensions()[0]-width-12)),py=Math.max(20,Math.min((a[1]+b[1])/2-12,dimensions()[1]-8));ctx.fillStyle='#101b1ee8';ctx.fillRect(px-5,py-15,width+10,21);ctx.fillStyle='#e7f2ef';ctx.fillText(label,px,py);}ctx.restore();};
 for(const r of state.rulers)segment(r.first.pixel,r.second.pixel,r.label+' · '+nf(r.distance_mm,3)+' мм');
 if(state.rulerMode&&state.rulerStart)segment(state.rulerStart,state.rulerHover||state.rulerStart,'',true);
}
$('ruler-toggle').onclick=()=>{state.rulerMode=!state.rulerMode;state.rulerStart=null;state.rulerHover=null;if(state.rulerMode){state.roiMode=false;state.roi=[];$('roi-controls').hidden=true;$('roi-info').textContent='';}renderRulers();draw();};
$('ruler-clear').onclick=()=>{state.rulers=[];state.rulerStart=null;state.rulerHover=null;renderRulers();draw();};
