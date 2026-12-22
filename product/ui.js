'use strict';
const $=id=>document.getElementById(id);
const slots=[0,40,240,2880], times=['Сразу','40 мин','4 ч','48 ч'];
const states={draft:'Сбор текстов',ready:'Готово к расчёту',review:'На сверке',confirmed:'Подтверждено'};
const messages={unauthorized:'Ключ не подошёл. Сверьте его с ключом текущего запуска.',time_order:'Проверьте фактическое время. Старт равен нулю, следующие значения должны возрастать.',invalid_input:'Проверьте текст и время. Допустимо до 600 слов и до 6000 знаков, не более 80 символов в слове.',stale_version:'Карточка изменилась в другой вкладке. Скопируйте несохранённый текст и нажмите «Обновить».',engine_busy:'Расчёт уже идёт. Повторите через секунду.',e5_unavailable:'Не удалось запустить E5. Проверьте локальные веса или выберите «Правила».',case_not_found:'Цепочка удалена. Обновите список.',invalid_state:'Действие недоступно для текущей версии. Обновите карточку.'};
let key='', card=null, slot=0, dirty=false, busy=false, focusCell=null;
const fmt=(x,n=2)=>x==null?'—':x.toFixed(n).replace('.',',').replace('-','−');
const stamp=x=>new Date(x).toLocaleString('ru-RU',{dateStyle:'short',timeStyle:'short'});
const short=x=>x.slice(0,8);
const write=(k,v)=>{$(k).textContent=v};
const visible=(k,v)=>{$(k).hidden=!v};
const node=(tag,text)=>{const a=document.createElement(tag);a.textContent=text;return a};
const accept=()=>!dirty||window.confirm('Перейти без сохранения введённого текста?');
const base='/v1/cases';
const path=()=>base+'/'+card.id;
async function request(method,url,body,version){
  const headers={Authorization:'Bearer '+key};
  if(body!==undefined)headers['Content-Type']='application/json';
  if(version!==undefined)headers['If-Match']='"'+version+'"';
  const r=await fetch(url,{method,headers,body:JSON.stringify(body),cache:'no-store'});
  if(!r.ok){
    let data={};try{data=await r.json()}catch{}
    throw new Error(messages[data.detail]||'Операция не выполнена. Код HTTP '+r.status);
  }
  return r.status===204?null:r.json();
}
async function act(job){
  if(busy)return;
  busy=true;visible('message',false);
  $('workspace').inert=true;
  try{await job()}catch(e){write('message',e.message||'Ошибка соединения');visible('message',true)}
  finally{busy=false;$('workspace').inert=false}
}
function bind(id,job){$(id).onclick=()=>act(job)}
function editSlot(i){
  slot=i;focusCell=null;dirty=false;
  const t=card.retellings.find(x=>x.slot===slots[i]);
  $('text').value=t?.text||'';$('elapsed').value=t?.elapsed_min??slots[i];$('elapsed').disabled=i===0;
  wordCount();draw();
}
function wordCount(){write('words',(($('text').value.match(/[а-яёa-z0-9]+/gi)||[]).length)+' слов')}
async function openCase(id,i=0){
  card=id?await request('GET',base+'/'+id):null;
  visible('case',!!card);visible('empty',!card);
  if(!card){
    dirty=false;focusCell=null;$('text').value='';
    for(const id of ['prose','history','matrix','evidence','extra','meta','summary','timeNote','instruction'])write(id,'');
    return;
  }
  $('cases').value=id;editSlot(i);
}
async function load(id,i=0){
  const all=[];
  for(let offset=0;;offset+=100){
    const rows=await request('GET',base+'?offset='+offset+'&limit=100');
    all.push(...rows);if(rows.length<100)break;
  }
  $('cases').replaceChildren(...all.map(x=>new Option(short(x.id)+' · '+stamp(x.updated_at)+' · '+states[x.state],x.id)));
  $('cases').disabled=!all.length;
  await openCase(all.some(x=>x.id===id)?id:all[0]?.id,i);
}
async function create(demo){
  if(!accept())return;
  const id=crypto.randomUUID();
  let row=await request('POST',base,{case_id:id,protocol:'loneliness-v1'});
  dirty=false;
  if(demo){
    const sample=await (await fetch('/example.json')).json();
    for(let i=0;i<4;i++)row=await request('PUT',base+'/'+id+'/retellings/'+slots[i],{elapsed_min:slots[i],text:sample[i]},row.version);
  }
  await load(id);
}
function displayMatrix(a){
  const box=$('matrix');box.replaceChildren();
  if(!a){
    box.append(node('p','После расчёта здесь появятся 24 детали, шесть сцен и переходы между моментами. Сначала сохраните все четыре текста.'));
    write('about','Проверьте, что использован рассказ «Об одиночестве». Программа рассчитана на его сюжет.');return;
  }
  const table=document.createElement('table'),head=table.insertRow();
  head.append(node('th','Что упомянуто'));
  times.forEach((v,i)=>{const h=node('th',v);if(slot===i)h.className='selected';head.append(h)});
  function add(kind,j){
    const scene=kind==='scene',arr=scene?a.current.scenes:a.current.bits;
    const label=(scene?a.scene_names:a.detail_names)[j];
    if(!scene&&$('filter').checked&&arr.every(r=>r[j]===arr[0][j]))return;
    const tr=table.insertRow();if(scene)tr.className='scene';
    tr.insertCell().textContent=label;
    slots.forEach((minute,i)=>{
      const cell=tr.insertCell(),b=node('button',arr[i][j]?'✓':'–');
      if(i===slot)cell.className='selected';
      if(arr[i][j])b.classList.add('on');
      if(a.overrides.some(e=>e.kind===kind&&e.slot===minute&&e.index===j+1))b.classList.add('edited');
      if(scene&&a.scene_checks[i].includes(j+1)){b.textContent+=' !';b.classList.add('alert')}
      b.setAttribute('aria-label',label+', '+times[i]+(arr[i][j]?', есть':', пропуск'));
      b.onclick=()=>{if(busy)return;slot=i;focusCell={kind,j};draw()};
      if(focusCell?.kind===kind&&focusCell.j===j&&i===slot)b.classList.add('current');
      cell.append(b);
    });
  }
  for(let g=0;g<6;g++){add('scene',g);for(let j=0;j<4;j++)add('detail',g*4+j)}
  box.append(table);
  write('about','Зелёные строки — сцены. Рамка выделяет правку, ! отмечает исходное предупреждение о связи событий. Выберите ячейку, чтобы сверить её с текстом.');
}
function readAnalysis(a){
  const text=card.retellings[slot];
  write('timeNote','Фактически прошло '+text.elapsed_min+' мин'+(slots[slot]!==text.elapsed_min?' · отклонение от протокола':''));
  write('prose',text.text);
  const box=$('evidence');box.replaceChildren();
  if(focusCell){
    const {kind,j}=focusCell,scene=kind==='scene';
    const name=(scene?a.scene_names:a.detail_names)[j];
    const value=(scene?a.current.scenes:a.current.bits)[slot][j];
    box.append(node('strong',name+' · '+(value?'есть':'пропуск')),node('p',scene?'Проверьте, кто и когда совершает действие. Оценка сцены не меняет отметки деталей.':card.evidence[slot][j]||'Правила не нашли совпадения. Проверьте перефразировку.'));
    if(card.state==='review'){
      const change=node('button',value?'Снять отметку':'Подтвердить наличие');
      const reset=node('button','Сбросить правку');
      const apply=v=>act(async()=>{
        const keep=focusCell;
        await request('PATCH',path()+'/review',{edits:[{slot:slots[slot],kind,index:j+1,value:v}]},card.version);
        await load(card.id,slot);focusCell=keep;draw();
      });
      change.onclick=()=>apply(1-value);reset.onclick=()=>apply(null);
      const controls=node('div','');controls.className='row';controls.append(change);
      if(a.overrides.some(e=>e.kind===kind&&e.slot===slots[slot]&&e.index===j+1))controls.append(reset);
      box.append(controls);
    }
  }else box.append(node('span','Выберите ячейку в таблице для просмотра подсказки и сверки.'));
  const d=a.discourse?.[slot];
  write('extra',d?'Связность E5 · тема '+fmt(d.topic,4)+' · связь соседей '+fmt(d.local,4)+' · порядок '+fmt(d.progression,4):a.discourse?'Менее 24 слов. Связность недоступна.':'');
  if(slot>0){
    const tr=a.current.transitions[slot-1],names=list=>list.map(x=>a.detail_names[x-1]).join(', ')||'нет';
    $('extra').append(node('p','К предыдущему замеру. Выбыли — '+names(tr.lost)+'. Появились — '+names(tr.gained)+'.'));
  }
  const done=card.state==='confirmed';
  visible('confirm',!done);visible('export',done);
  write('instruction',(done?'Редактирование закрыто. ':'Проверьте все детали старта и изменившиеся строки. ')+
   'Ручных отметок — '+a.overrides.length+'. До сверки L = '+fmt(a.automatic.loss_pp)+' п. п. Пропуски D считаются от деталей первого текста. Прочерк означает, что старт пуст.');
}
function draw(){
  const a=card.analysis;
  write('state',states[card.state]);write('meta','Цепочка '+short(card.id)+' · версия '+card.version);
  for(const id of ['reading','actions','filterLabel'])visible(id,!!a);
  for(const id of ['editor','launch'])visible(id,!a);
  const summary=$('summary');summary.replaceChildren();
  function metric(label,value,note){const b=node('div',label);b.append(node('strong',value),document.createTextNode(note));summary.append(b)}
  times.forEach((name,i)=>{
    const t=card.retellings.find(x=>x.slot===slots[i]);
    metric(name,a?a.current.counts[i]+' / 24':t?'✓':'—',a?fmt(a.current.coverage_pct[i],1)+' %':t?'сохранён':'ожидается');
  });
  metric('Потеря L',a?fmt(a.current.loss_pp):'—','проц. пункты');
  metric('Пропуски D',a?fmt(a.current.omission_pct):'—','% от старта');
  $('times').replaceChildren(...times.map((label,i)=>{
    const b=node('button',label);if(i===slot)b.className='active';
    b.onclick=()=>{if(i!==slot&&accept())editSlot(i)};return b;
  }));
  $('analyze').disabled=card.state!=='ready'||dirty;
  write('guide',card.state==='ready'?'Сверьте тексты и время. После расчёта тексты фиксируются. Для E5 нужны локальные веса.':'Сохранено '+card.retellings.length+' из 4. Можно вернуться позже с ключом следующего запуска.');
  if(a)readAnalysis(a);
  else for(const id of ['prose','evidence','extra','timeNote','instruction'])write(id,'');
  displayMatrix(a);
  $('history').replaceChildren(...card.history.slice().reverse().map(e=>{
    const action=({create:'Создана цепочка',analysis:'Рассчитаны показатели',review:'Правки',confirm:'Подтверждено'})[e.action]||'Сохранён текст · '+times[slots.indexOf(Number(e.action.slice(4)))];
    const edits=e.edits.map(v=>times[slots.indexOf(v.slot)]+' · '+(v.kind==='detail'?a.detail_names:a.scene_names)[v.index-1]+' '+(v.value??'сброс')).join(', ');
    return node('p',e.version+' · '+stamp(e.recorded_at)+' · '+action+' '+edits);
  }));
}
bind('enter',async()=>{
  key=$('token').value.trim();$('token').value='';
  await load();visible('login',false);visible('workspace',true);visible('leave',true);
});
$('token').onkeydown=e=>{if(e.key==='Enter')$('enter').click()};
$('leave').onclick=()=>{if(!busy&&accept()){dirty=false;key='';location.reload()}};
bind('demo',()=>create(true));bind('create',()=>create(false));
bind('reload',async()=>{if(accept())await load(card?.id,slot)});
$('cases').onchange=()=>{if(accept())act(()=>openCase($('cases').value));else $('cases').value=card.id};
$('filter').onchange=draw;
$('text').oninput=$('elapsed').oninput=()=>{dirty=true;wordCount();$('analyze').disabled=true};
bind('save',async()=>{
  const minute=slots[slot],elapsed=$('elapsed').value;
  if(elapsed==='')throw new Error('Укажите время в минутах.');
  await request('PUT',path()+'/retellings/'+minute,{text:$('text').value,elapsed_min:Number(elapsed)},card.version);
  const missing=slots.findIndex(m=>m!==minute&&!card.retellings.some(t=>t.slot===m));
  await load(card.id,missing===-1?slot:missing);
});
bind('analyze',async()=>{
  write('message','Идёт расчёт…');visible('message',true);
  await request('POST',path()+'/analysis',{profile:$('profile').value},card.version);
  await load(card.id);visible('message',false);
});
bind('confirm',async()=>{
  if(!window.confirm('Завершить сверку? Исправить результат после подтверждения будет нельзя.'))return;
  await request('POST',path()+'/confirm',undefined,card.version);await load(card.id,slot);
});
bind('remove',async()=>{
  if(!window.confirm('Удалить цепочку '+short(card.id)+' с текстами и правками? Это действие необратимо.'))return;
  await request('DELETE',path(),undefined,card.version);dirty=false;await load();
});
bind('export',async()=>{
  const data=await request('GET',path()+'/report');
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  link.download='retelling-'+short(card.id)+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
});
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=''}};
