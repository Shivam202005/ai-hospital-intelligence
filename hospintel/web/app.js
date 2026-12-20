'use strict';
const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = n => n==null?'—':n.toLocaleString('en-IN',{maximumFractionDigits:2});
const money = n=>'₹'+fmt(n);
function readable(key){
 const labels={diag_1:'Primary diagnosis',diag_2:'Secondary diagnosis',diag_3:'Third diagnosis',number_inpatient:'Previous inpatient visits',number_emergency:'Previous emergency visits',number_outpatient:'Previous outpatient visits',time_in_hospital:'Hospital days',A1Cresult:'A1C result',max_glu_serum:'Maximum serum glucose',diabetesMed:'Diabetes medication',mae:'MAE',rmse:'RMSE',wape_pct:'WAPE (%)',aggregate_error_pct:'Aggregate error (%)',rf_1:'Random forest 1'};
 const raw=key.replace(/^(num|cat)__/,'');
 return labels[raw] || raw.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase()).replace(/ id( |$)/g,' ID$1').replace(/ pct$/,' (%)');
}
const card=(label,value,sub='')=>'<div class="card"><small>'+esc(label)+'</small><div class="metric">'+esc(value)+'</div><div class="sub">'+esc(sub)+'</div></div>';
const grid=(...items)=>'<div class="grid">'+items.join('')+'</div>';
const table=(cols,rows)=>'<div class="scroll"><table><thead><tr>'+cols.map(c=>'<th>'+esc(c)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const select=(label,id,options,chosen)=>'<label>'+esc(label)+'<select name="'+esc(id)+'">'+options.map(v=>'<option '+(v==chosen?'selected':'')+'>'+esc(v)+'</option>').join('')+'</select></label>';
const input=(label,k,v,type='number',attr='min="0" step="any"')=>'<label>'+esc(label)+'<input required name="'+esc(k)+'" type="'+type+'" value="'+esc(v)+'" '+attr+'></label>';
const fields=map=>'<div class="fields">'+Object.entries(map).map(([k,[l,v]])=>input(l,k,v)).join('')+'</div>';
const values=f=>Object.fromEntries(Array.from(f.elements).filter(i=>i.name).map(i=>[i.name,i.type==='number'?i.valueAsNumber:i.value]));
const view=$('#view');
const warn=s=>'<div class="warn">'+esc(s)+'</div>';
let current,controller,origin,cache;
async function api(path,body){
 const res=await fetch('/api/v1/'+path,{signal:controller.signal,...(body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})});
 if(!res.ok){let error=await res.json().catch(()=>({}));throw Error(error.detail||'Local module failed. Check the server terminal and System page.');}
 return res.json();
}
async function run(task){
 $('#error').textContent='';
 try{await task()}catch(e){if(e.name!=='AbortError'){$('#error').textContent=e.message;if(view.textContent==='Loading…')view.innerHTML='';}}
}
function bind(id,task){
 const form=$(id);
 form.oninput=()=>{$(id+'Result').innerHTML='';$('#error').textContent='';};
 form.onsubmit=e=>{e.preventDefault();const snapshot=JSON.stringify(values(form));const btn=form.querySelector('button');btn.disabled=true;
 run(async()=>{try{const html=await task(values(form));if(form.isConnected&&snapshot===JSON.stringify(values(form)))$(id+'Result').innerHTML=html;}finally{btn.disabled=false}})};
}
function explain(e){
 if(!e)return warn('Contribution breakdown unavailable for this model version.');
 const max=Math.max(...e.terms.map(x=>Math.abs(x.change)),.0001);
 return '<details open><summary>What shaped the estimate?</summary><p>'+esc(e.unit)+' · Base '+fmt(e.base)+' → output '+fmt(e.reconstructed)+'. Largest contributions shown. These are associations, not causes.</p>'+e.terms.slice(0,7).map(x=>'<div class="row"><span>'+esc(readable(x.feature))+'</span><b>'+(x.change>0?'+':'')+fmt(x.change)+'</b></div><div class="bar"><div class="'+(x.change<0?'neg':'')+'" style="width:'+100*Math.abs(x.change)/max+'%"></div></div>').join('')+'</details>';
}
function chart(data){
 const top=Math.max(10,Math.ceil(Math.max(...data.map(x=>x.beds),...data.map(x=>x.admissions))/20)*20);
 const y=v=>192-v*168/top;
 const line=(key,color)=>'<polyline fill="none" stroke="'+color+'" stroke-width="3" stroke-linejoin="round" points="'+data.map((r,i)=>(45+i*680/27)+','+y(r[key])).join(' ')+'"/>';
 return '<div class="card"><div class="row"><h2>Last 28 days</h2><span class="sub"><b class="good">● EOD occupancy</b>　<span style="color:#5366cc">● Daily admissions</span></span></div><div class="scroll"><svg viewBox="0 0 770 227" role="img" aria-label="Historical counts over the 28 days through the forecast origin">'+[0,.25,.5,.75,1].map(f=>'<path d="M42 '+y(f*top)+'H730" stroke="#e2eaed"/><text x="5" y="'+(y(f*top)+5)+'" fill="#527080">'+fmt(f*top)+'</text>').join('')+line('beds','#008575')+line('admissions','#5366cc')+[0,7,14,21,27].map(i=>'<text x="'+(22+i*680/27)+'" y="218" fill="#527080">'+esc(data[i].date.slice(5))+'</text>').join('')+'</svg></div></div>';
}
async function forecasts(){
 const dates=await api('dates');origin=origin||dates.at(-1);
 if(!cache||cache.origin!==origin)cache=await api('forecast?origin='+origin);
 const {history,forecasts:r}=cache;
 const band=p=>fmt(p.lower)+' – '+fmt(p.upper);
 view.innerHTML='<div class="row">'+select('Forecast origin · end of day','date',dates.slice().reverse(),origin)+'<button id="use">Plan capacity →</button></div>'+
 grid(card('At origin',history.at(-1).beds,'Reconstructed occupied beds'),...r.map(x=>card('Day +'+x.horizon,fmt(x.occupancy.predicted_occupancy),'Beds · '+x.occupancy.target_date)))+
 chart(history)+'<div class="card"><h2>Target-day estimates</h2>'+table(['Target','Admissions','Interval','Beds','Interval','Persistence'],r.map(x=>[x.occupancy.target_date,fmt(x.admissions.predicted_admissions),band(x.admissions.prediction_interval),fmt(x.occupancy.predicted_occupancy),band(x.occupancy.prediction_interval),history.at(-1).beds]))+'</div>'+
 warn('Nominal 90% intervals undercovered on historical tests. Persistence beat the selected occupancy models on the held-out evaluation. Cohort counts do not measure total hospital demand.')+
 '<details><summary>Reveal recorded outcomes</summary>'+table(['Target','Admissions','Reconstructed beds','Bed error (forecast − actual)'],r.map(x=>[x.occupancy.target_date,x.actual_admissions,x.actual_beds,fmt(x.occupancy.predicted_occupancy-x.actual_beds)]))+'</details>'+
 '<div class="card"><h2>Inside the forecast</h2>'+r.map(x=>{const c=x.occupancy.components;return '<p><b>Day +'+x.horizon+'</b> · '+(c?fmt(c.existing_remaining)+' existing stays + '+fmt(c.new_remaining)+' expected new stays remaining, using historical survival and weekday arrivals.':'Mean occupancy over the previous 28 days.')+' Admissions use '+(x.horizon===1?'a random forest.':'the historical target weekday mean.')+'</p>'}).join('')+'</div>'+explain(r[0].admissions.explanation);
 $('[name=date]').onchange=e=>{origin=e.target.value;cache=null;go(0)};
 $('#use').onclick=()=>go(1);
}
async function beds(){
 const options=['Manual example'];
 if(cache)for(const x of cache.forecasts)for(const kind of ['Estimate','Upper interval','Persistence'])options.push('Day +'+x.horizon+' · '+kind);
 view.innerHTML='<form id="plan">'+select('Source'+(cache?' · '+cache.origin:' · open Forecasts to load historical inputs'),'source',options,options[1])+
 fields({requirement:['Beds needed',164],staffed_beds:['Staffed beds',150],physical_beds:['Physical beds',175],surge_limit:['Surge limit',15],staffing_limit:['Extra beds staff can cover',10],activation_cost:['Activation per bed (₹)',1500],shortage_penalty:['Shortfall penalty (₹)',5000],budget:['Daily budget (₹)',25000]})+'<div class="row"><button>Optimize beds</button><button type="button" class="alt" id="example">Try 164-bed shortage scenario</button></div></form><div id="planResult"></div>';
 const src=$('[name=source]'),d=$('[name=requirement]');
 let precise;
 function sync(){let i=src.selectedIndex-1;d.readOnly=i>=0;
 if(i<0){d.value=164;return}const o=cache.forecasts[Math.floor(i/3)].occupancy;
 precise=[o.predicted_occupancy,o.prediction_interval.upper,cache.history.at(-1).beds][i%3];
 d.value=precise.toFixed(2)}
 src.onchange=sync;sync();
 bind('#plan',async({source,requirement,...scenario})=>{
 if(d.readOnly) requirement=precise;
 const p=await api('optimization/beds',{requirement,scenario});
 const spare=scenario.staffed_beds-p.requirement;
 const status=spare>=0 ? 'Existing capacity covers the estimate with '+spare+' staffed beds to spare.' :
   p.remaining_shortage ? 'A shortfall of '+p.remaining_shortage+' beds remains after activation.' : 'The proposed activation covers the estimated shortfall.';
 return '<div class="outcome'+(p.remaining_shortage?' shortage':'')+'">'+esc(status)+'</div>'+grid(card('Initial gap',p.initial_gap,'Rounded demand '+p.requirement),card('Activate',p.activated_beds,'Cost '+money(p.activation_cost)),card('Uncovered',p.remaining_shortage,'Forecast shortfall'),card('Objective',money(p.objective),'Cost + modeled penalty'))+
 '<div class="card"><h2>Feasible surge · '+p.max_activation+' beds</h2>'+table(['Constraint','Extra beds','Limit'],Object.entries(p.limits).map(([k,v])=>[k,v,v===p.max_activation?'Limits maximum surge':'—']))+
 '<p>The solver minimizes activation cost plus the penalty on uncovered beds. A low penalty can leave feasible beds unused. Each date is independent.</p></div>';});
 $('#example').onclick=()=>{
   const form=$('#plan');
   if(form.querySelector('button').disabled)return;
   form.reset();src.selectedIndex=0;sync();
   $('#planResult').innerHTML='';
   form.requestSubmit();
 };
 $('#plan').requestSubmit();
}
async function finance(){
 view.innerHTML='<form id="fin">'+fields({staffed_beds:['Staffed beds',150],days:['Period in days',30],current_occupancy_pct:['Current occupancy %',70],target_occupancy_pct:['Target occupancy %',75],revenue_per_bed_day:['Bed-day revenue (₹)',5000],contribution_margin_pct:['Contribution margin %',30],other_savings:['Other savings (₹)',0],software_cost:['Software cost (₹)',25000],implementation_cost:['Implementation cost (₹)',0]})+'<button>Calculate scenario</button></form><div id="finResult"></div>';
 bind('#fin',async data=>{const f=await api('finance/scenario',data);return grid(card('Extra bed-days',fmt(f.additional_occupied_bed_days)),card('Gross revenue change',money(f.incremental_gross_revenue)),card('Net modeled benefit',money(f.net_modeled_benefit)),card('Scenario ROI',f.scenario_roi_pct==null?'Undefined':fmt(f.scenario_roi_pct)+'%'))+'<p>Contribution '+money(f.incremental_contribution)+' + other savings '+money(data.other_savings)+' − program cost '+money(f.total_program_cost)+'</p>'+warn(f.warnings.join(' '))});$('#fin').requestSubmit();
}
async function stay(){
 const c=await api('los');
 view.innerHTML='<form id="stay"><h2>Individual length of stay</h2><div class="fields">'+input('Age','age',55,'number','step="any" min="'+Number(c.age.minimum)+'" max="'+Number(c.age.maximum)+'"')+['gender','residence','admission_type'].map(k=>select(readable(k),k,c[k].allowed_values)).join('')+input('Admission date','admission_date',origin||'2019-03-24','date','')+'</div><button>Estimate stay</button></form><div id="stayResult"></div><form id="cohort"><h2>Cohort bed-days</h2><div class="fields">'+input('Admission count','count',20,'number','min="0" step="1"')+'</div><button>Estimate total</button></form><div id="cohortResult"></div>';
 bind('#stay',async d=>{const p=await api('los',d),b=p.prediction_interval;return grid(card('Calendar days',fmt(p.predicted_los_days),readable(p.model)),card('Nominal 90% interval',fmt(b.lower_days)+' – '+fmt(b.upper_days),'Historical coverage '+fmt(b.historical_test_coverage_pct)+'%'))+explain(p.explanation)+warn(p.warnings.join(' '))});
 bind('#cohort',async d=>{const p=await api('bed-days?count='+d.count);return grid(card('Total bed-days',fmt(p.estimated_total_bed_days),'Training mean '+fmt(p.estimated_mean_los_days)+' days'))+warn(p.warning)});
}
function downloadCSV(name,rows){
 const csv=rows.map(row=>row.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\r\n');
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'}));
 a.download=name;
 a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),10000);
}
function setupBatch(spec){
 const single=$('#uci'),singleResult=$('#uciResult');
 const tabs=document.createElement('div');
 tabs.className='batchTabs';
 tabs.innerHTML='<button aria-pressed="true">Single encounter</button><button aria-pressed="false">CSV batch</button>';
 single.before(tabs);
 const panel=document.createElement('div');
 panel.hidden=true;
 panel.innerHTML=`<form id="batch">
 <h2>Score a CSV file</h2>
 <p>Use 1–500 synthetic encounters, UTF-8, up to 2 MiB. Keep all ${Object.keys(spec).length} columns. Use whole numbers for counts and the exact category codes from the form.</p>
 <button type="button" class="secondary" id="template">Download sample CSV</button>
 <label>CSV file<input required type="file" accept=".csv,text/csv" id="batchFile"></label>
 <button type="submit">Score CSV</button>
 <p class="note">The local server processes the file in memory. Results follow input order and omit input fields.</p></form>
 <div id="batchOutput"></div>`;
 view.append(panel);
 const form=$('#batch'),file=$('#batchFile'),output=$('#batchOutput'),submit=form.querySelector('[type=submit]');
 const signal=controller.signal;
 const example=values(single);
 $('#template').onclick=()=>downloadCSV('synthetic_encounters.csv',[Object.keys(spec),Object.values(example),Object.keys(spec).map(k=>k==='number_inpatient'?2:example[k])]);
 [...tabs.children].forEach((button,i)=>button.onclick=()=>{
  single.hidden=singleResult.hidden=!!i;
  panel.hidden=!i;
  $('#error').textContent='';
  [...tabs.children].forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
 });
 file.onchange=()=>{output.replaceChildren();$('#error').textContent=''};
 form.onsubmit=async event=>{
  event.preventDefault();
  output.replaceChildren();
  const upload=file.files[0];
  if(!upload)return;
  file.disabled=submit.disabled=true;
  output.textContent='Checking and scoring records…';
  try{
   if(upload.size>2097152)throw Error('CSV exceeds 2 MiB.');
   const response=await fetch('/api/v1/readmission/batch',{method:'POST',headers:{'Content-Type':'text/csv'},body:upload,signal});
   const data=await response.json();
   if(!response.ok)throw Error(data.detail||'Batch scoring failed.');
   const rows=data.results;
   const flagged=rows.filter(r=>r.above_threshold).length;
   output.innerHTML=grid(card('Records scored',rows.length),card('At or above threshold',flagged),card('Below threshold',rows.length-flagged),card('Saved threshold',fmt(100*data.threshold)+'%'))+
    '<section><button id="downloadBatch">Download results CSV</button><p>30-day UCI model scores · synthetic encounters</p>'+
    table(['Record','Score','Threshold comparison'],rows.map(r=>[r.record,fmt(100*r.probability)+'%',r.above_threshold?'At or above':'Below']))+'</section>';
   output.querySelector('button').onclick=()=>downloadCSV('readmission_scores.csv',[
    ['record','probability','threshold','above_threshold'],...rows.map(r=>[r.record,r.probability,data.threshold,r.above_threshold])]);
  }catch(e){if(!signal.aborted)output.innerHTML=warn(e.message)}
  finally{file.disabled=submit.disabled=false}
 };
}
async function risk(){
 const spec=await api('readmission');
 const sample={age:'[60-70)',gender:'Female',time_in_hospital:4,num_lab_procedures:42,num_medications:12,number_diagnoses:6,admission_type_id:1,admission_source_id:7,discharge_disposition_id:1,diabetesMed:'Yes',change:'No',diag_1:'250',diag_2:'401',diag_3:'428'};
 view.innerHTML=warn('Separate US diabetes population. Synthetic defaults are for software testing. Review every field. This score is not a clinical recommendation.')+'<form id="uci"><div class="fields">'+Object.entries(spec).map(([k,v])=>v?select(readable(k),k,v,sample[k]??'No'):input(readable(k),k,sample[k]??0)).join('')+'</div><button>Score synthetic encounter</button></form><div id="uciResult"></div>';
 setupBatch(spec);
 bind('#uci',async d=>{for(const [k,v] of Object.entries(spec))if(v)d[k]=v.find(x=>String(x)===d[k]);
 const r=await api('readmission',d);return grid(card('30-day model score',fmt(100*r.probability)+'%'),card('Saved threshold',fmt(100*r.threshold)+'%',r.above_threshold?'At or above threshold':'Below threshold'))+explain(r.explanation)});
}
async function reports(){
 view.innerHTML=select('Saved evaluation','report',['admissions','occupancy','stay','resources','finance'])+'<div id="rows"></div>';
 const pick=$('[name=report]');
 async function load(){
 const name=pick.value;$('#rows').innerHTML='';$('#error').textContent='';
 const rows=await api('reports/'+name);
 if(!pick.isConnected||pick.value!==name)return;
 $('#rows').innerHTML='<div class="card"><div class="row"><h2>'+rows.length+' report rows</h2><button id="download">Download CSV</button></div>'+table(Object.keys(rows[0]).map(readable),rows.map(r=>Object.values(r).map(v=>typeof v==='number'?fmt(v):v??'—')))+'</div>';
 $('#download').onclick=()=>{const a=document.createElement('a');a.href='/api/v1/export/'+name;a.download=name+'.csv';a.click()};
 }
 pick.onchange=()=>run(load);await load();
}
async function system(){
 const data=await api('health');
 view.innerHTML='<div class="card">'+table(['Component','Load status'],Object.entries(data.components))+'</div><p>Loaded means the local file opened. Run the verification script to check prediction consistency. Restart the server after changing model files.</p><a href="/openapi.json">API schema</a>';
}
const pages=[
 ['Forecasts','Demand outlook','HDHI · historical replay','Daily admissions and reconstructed end-of-day occupancy at three forecast horizons.',forecasts],
 ['Bed planner','Bed capacity planner','Operations · simulation','Choose a forecast or enter a hypothetical target. Capacity and costs are scenario assumptions.',beds],
 ['Cost impact','Financial scenario','Finance · simulation','Independent illustration. Do not add optimization penalties to savings.',finance],
 ['Length of stay','Length of stay','HDHI · research','Estimate calendar days for a synthetic admission or total bed-days for a group.',stay],
 ['Readmission','Readmission risk','UCI · separate population','30-day XGBoost model using the saved preprocessing pipeline.',risk],
 ['Evaluation','Evaluation reports','Evidence · saved results','Compare horizons separately. Target dates overlap across horizons.',reports],
 ['System','System checks','Local environment','Models and source data remain on this computer.',system]];
function go(i){
 controller?.abort();controller=new AbortController();current=i;
 const [,title,crumb,lead,load]=pages[i];
 $('h1').textContent=title;$('#lead').textContent=lead;$('#crumb').textContent=crumb.toUpperCase();
 document.querySelectorAll('nav button').forEach((b,j)=>b.classList.toggle('active',i===j));
 view.textContent='Loading…';window.scrollTo(0,0);run(load);
}
pages.forEach(([title],i)=>{const b=document.createElement('button');b.innerHTML='<span>0'+(i+1)+'</span>'+title;b.onclick=()=>go(i);$('nav').appendChild(b)});
document.addEventListener('change',event=>{
 const el=event.target;
 if(el.type==='number' && !el.readOnly && Number.isFinite(el.valueAsNumber) && /^0[0-9]/.test(el.value))el.value=String(el.valueAsNumber);
});
$('#print').onclick=()=>window.print();go(0);
