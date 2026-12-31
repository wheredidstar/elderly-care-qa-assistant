# -*- coding: utf-8 -*-
"""初始化演示数据：data/family_doctors.csv、data/profiles.json、data/reminders.json、data/agent_memory.json。

用法：python make_seed_data.py          # 生成缺失的文件（已有数据不覆盖）
      python make_seed_data.py --force  # 提醒与长期记忆也重置为空
所有家庭医生、电话、地址均为课程演示用模拟数据。
"""
import csv
import io
import json
import os
import sys
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')

# CSV 列：community,team,org,doctor,title,phone,work_time,address,specialty,materials,packages
# specialty 用 "；" 分隔；materials 用 "；" 分隔；packages 用 "|" 分隔，每个包为 code:name:items:fee:valid_period
DOCTOR_ROWS = [
    dict(community='和平里社区', team='和平里家庭医生一队', org='和平里社区卫生服务中心',
         doctor='李秀兰', title='主任医师', phone='010-5550-0101',
         work_time='周一至周五 8:00-12:00，14:00-17:00', address='和平里东街 12 号 一层全科诊室',
         specialty='高血压；糖尿病；老年慢病综合管理',
         materials='身份证或医保卡；近期体检报告或化验单；正在服用的药品清单',
         packages='hypertension:高血压全程管理包:每月随访1次、血压监测指导、用药调整建议、每年1次健康评估:免费:1年'
                  '|diabetes:糖尿病健康管理包:每季度随访1次、血糖监测与饮食指导、足部检查提醒:免费:1年'
                  '|general:一般签约服务包:健康咨询、每年1次健康评估、转诊协助:免费:1年'),
    dict(community='和平里社区', team='和平里家庭医生二队', org='和平里社区卫生服务中心',
         doctor='王建国', title='主治医师', phone='010-5550-0102',
         work_time='周一至周六 8:00-12:00', address='和平里东街 12 号 二层全科诊室',
         specialty='慢阻肺；老年综合评估；长期卧床照护指导',
         materials='身份证或医保卡；出院小结或既往病历；正在服用的药品清单',
         packages='general:一般签约服务包:健康咨询、每年1次健康评估、转诊协助:免费:1年'
                  '|hypertension:高血压全程管理包:每月随访1次、血压监测指导、用药调整建议、每年1次健康评估:免费:1年'),
    dict(community='朝阳门社区', team='朝阳门家庭医生团队', org='朝阳门社区卫生服务中心',
         doctor='赵敏', title='副主任医师', phone='010-5550-0201',
         work_time='周一至周五 8:30-12:00，13:30-17:00', address='朝阳门南小街 8 号 全科门诊',
         specialty='糖尿病；甲状腺疾病；老年营养',
         materials='身份证或医保卡；近期血糖或糖化血红蛋白报告',
         packages='diabetes:糖尿病健康管理包:每季度随访1次、血糖监测与饮食指导、足部检查提醒:免费:1年'
                  '|general:一般签约服务包:健康咨询、每年1次健康评估、转诊协助:免费:1年'),
    dict(community='幸福里社区', team='幸福里家庭医生团队', org='幸福里社区卫生服务站',
         doctor='陈晨', title='主治医师', phone='010-5550-0301',
         work_time='周一至周五 8:00-12:00，14:00-17:30', address='幸福里小区 3 号楼底商 社区卫生服务站',
         specialty='高血压；冠心病；脑卒中后康复随访',
         materials='身份证或医保卡；近期体检报告',
         packages='hypertension:高血压全程管理包:每月随访1次、血压监测指导、用药调整建议、每年1次健康评估:免费:1年'
                  '|general:一般签约服务包:健康咨询、每年1次健康评估、转诊协助:免费:1年'),
]

PROFILES = {
    'version': 1,
    'current_profile_id': 'P20261231-001',
    'profiles': [{
        'profile_id': 'P20261231-001',
        'role': '家属',
        'name': '胡冰冰',
        'community': '和平里社区',
        'created_at': '2026-12-31 09:00:00',
        'patients': [
            {'patient_id': 'PT-001', 'name': '奶奶', 'age': 78, 'community': '和平里社区',
             'tags': ['高血压', '糖尿病'], 'phone': '138****0000'},
            {'patient_id': 'PT-002', 'name': '爷爷', 'age': 81, 'community': '和平里社区',
             'tags': ['高血压'], 'phone': ''},
        ],
    }],
}


def write_json(path, obj, backup=False):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    if backup and os.path.exists(path):
        import shutil
        shutil.copy2(path, path + '.bak')
    os.replace(tmp, path)


def write_doctors(path):
    cols = ['community', 'team', 'org', 'doctor', 'title', 'phone', 'work_time',
            'address', 'specialty', 'materials', 'packages']
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator='\n')
    w.writeheader()
    for row in DOCTOR_ROWS:
        w.writerow(row)
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        f.write(buf.getvalue())


def ensure_seed(force=False, verbose=False):
    os.makedirs(DATA_DIR, exist_ok=True)
    created = []
    docs = os.path.join(DATA_DIR, 'family_doctors.csv')
    if force or not os.path.exists(docs):
        write_doctors(docs)
        created.append('family_doctors.csv')
    prof = os.path.join(DATA_DIR, 'profiles.json')
    if force or not os.path.exists(prof):
        write_json(prof, PROFILES)
        created.append('profiles.json')
    rem = os.path.join(DATA_DIR, 'reminders.json')
    if force or not os.path.exists(rem):
        write_json(rem, {'version': 1, 'reminders': []})
        created.append('reminders.json')
    mem = os.path.join(DATA_DIR, 'agent_memory.json')
    if force or not os.path.exists(mem):
        write_json(mem, {'version': 1, 'patients': {}, 'updated_at': ''})
        created.append('agent_memory.json')
    if verbose:
        print('初始化数据：%s' % ('、'.join(created) if created else '已存在，未改动'))

    # 修正记忆文件中旧的挂号结构（本阶段为提醒摘要结构）
    mem_data = json.load(open(mem, encoding='utf-8'))
    if 'version' not in mem_data or 'patients' not in mem_data:
        mem_data = {'version': 1, 'patients': {}, 'updated_at': ''}
        write_json(mem, mem_data, backup=True)
    # 清掉上阶段 fc_triage 留下的 patients 结构：没有 reminders 字段视为旧格式
    for name, node in list(mem_data.get('patients', {}).items()):
        if not isinstance(node, dict) or 'reminders' not in node:
            mem_data['patients'].pop(name)
            write_json(mem, mem_data, backup=True)
            break
    return created


if __name__ == '__main__':
    force = '--force' in sys.argv
    if force:
        ensure_seed(force=True, verbose=True)
    else:
        ensure_seed(verbose=True)
    print('数据目录：%s' % DATA_DIR)
