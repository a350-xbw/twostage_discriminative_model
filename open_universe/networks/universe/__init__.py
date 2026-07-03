# Copyright 2024 LY Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The UNIVERSE++ and UNIVERSE models

Author: Robin Scheibler (@fakufaku)
"""
from .lora import UniverseLoRA
from .mdn import MixtureDensityNetworkLoss
from .lora_freq import UniverseGANLoRA

from .universe_sb import Universe as Universe_sb
from .universe_gan_sb import UniverseGAN as UniverseGAN_sb

from .universe_fm import Universe as Universe_fm
from .universe_gan_fm import UniverseGAN as UniverseGAN_fm

from .condition_customizedlookahead import ConditionerNetwork as ConditionerNetwork_customizedlookahead
from .score_customizedlookahead import ScoreNetwork as ScoreNetwork_customizedlookahead
