"""Load the existing object's production prompt and explicit inference settings."""
import json
import re
from pathlib import Path


def normalize(value):
    return ' '.join(re.findall(r'[a-z0-9]+',value.casefold()))


class Catalog:
    def __init__(self,path):
        self.path=Path(path).resolve();self.data=json.loads(self.path.read_text(encoding='utf-8'))
        self.objects=self.data['objects']
        if len({o['id'] for o in self.objects})!=len(self.objects):raise ValueError('Duplicate object IDs')
        for item in self.objects:
            if not item.get('prompt') or not item.get('id'):raise ValueError('Each object needs an ID and production prompt')

    def resolve(self,name):
        query=normalize(name)
        exact=[o for o in self.objects if query in (normalize(o['id']),normalize(o['name']))]
        matches=exact or [o for o in self.objects if query and any(query in normalize(o[k]) for k in ('id','name'))]
        if len(matches)!=1:raise ValueError('Unknown or ambiguous object; use an exact ID: '+', '.join(o['id'] for o in matches or self.objects))
        item=dict(matches[0]);defaults=self.data.get('defaults',{})
        for key,value in {'box_threshold':.4,'text_threshold':.15,'sam_mask_threshold':0.,'sam_min_iou':0.}.items():
            item.setdefault(key,defaults.get(key,value))
        item.setdefault('max_objects',item.get('expected_instances',1))
        for key in ('box_threshold','text_threshold','sam_min_iou'):
            if not 0<=float(item[key])<=1:raise ValueError(f'Invalid {key}')
        if int(item['max_objects'])<1:raise ValueError('max_objects must be positive')
        return item
