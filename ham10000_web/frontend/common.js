const $=id=>document.getElementById(id);
const pct=p=>p==null?"–":(p*100).toFixed(1)+"%";
const D={mel:["U hắc tố (melanoma)","Melanoma","Cao","Ung thư từ tế bào sắc tố, có thể di căn sớm.","Khám bác sĩ da liễu càng sớm càng tốt."],
bcc:["Ung thư biểu mô tế bào đáy","Basal cell carcinoma","Cao","Ung thư da thường gặp, phát triển chậm, hiếm di căn nhưng có thể phá hủy mô tại chỗ.","Khám da liễu sớm để chẩn đoán và điều trị."],
akiec:["Dày sừng quang hóa / Bowen","Actinic keratosis / Bowen’s disease","TB","Tổn thương tiền ung thư hoặc ung thư tế bào gai tại chỗ.","Cần bác sĩ đánh giá và điều trị."],
bkl:["Tổn thương sừng hóa lành tính","Benign keratosis-like lesions","Thấp","Gồm dày sừng tiết bã, đồi mồi, dày sừng dạng lichen.","Theo dõi; đi khám nếu thay đổi nhanh."],
df:["U xơ da","Dermatofibroma","Thấp","Nốt xơ lành tính, cứng, hay gặp ở chân.","Thường không cần điều trị."],
nv:["Nốt ruồi sắc tố","Melanocytic nevus","Thấp","Cụm tế bào sắc tố lành tính.","Đi khám nếu đổi hình dạng, màu sắc hoặc kích thước."],
vasc:["Tổn thương mạch máu","Vascular lesion","Thấp","U máu, u mạch sừng hóa, u hạt sinh mủ.","Đi khám nếu chảy máu hoặc lớn nhanh."]};
const tag=c=>`<span class="tag ${D[c][2]}">Nguy cơ ${D[c][2]==="TB"?"trung bình":D[c][2].toLowerCase()}</span>`;
const bar=(n,p,t=pct(p))=>`<div class="row"><span>${n}</span><div class="bar"><i style="width:${p*100}%"></i></div><span>${t}</span></div>`;
const img=c=>`<img class="pic" src="images/${c}.jpg" alt="" onerror="this.removeAttribute('src')">`;
async function history(){const all=[];let d;do{const r=await fetch("/api/history?limit=200&offset="+all.length);if(!r.ok)throw 0;d=await r.json();all.push(...d.items)}while(d.items.length&&all.length<d.total);return all}
const nav=[["index","Tổng quan"],["chan-doan","Chẩn đoán"],["thu-vien","Thư viện bệnh"],["lich-su","Lịch sử"],["thong-ke","Thống kê"]];
document.body.insertAdjacentHTML("afterbegin",`<aside><b>DerMAI</b>${nav.map(([f,t])=>`<a href="${f}.html" class="${location.pathname.endsWith(f+".html")||(f==="index"&&location.pathname==="/")?"on":""}">${t}</a>`).join("")}</aside>`);
document.querySelector("main").insertAdjacentHTML("afterbegin",'<p class="note">Lưu ý: đây là công cụ hỗ trợ tham khảo, không thay thế chẩn đoán của bác sĩ chuyên khoa da liễu.</p>');
