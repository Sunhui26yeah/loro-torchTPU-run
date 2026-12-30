# attempt 0 (setup): dataset download on the TPU VM. Working directory: ~/loro (TPU VM). No environment variables.
cd ~/loro && bash data.sh
# data.sh:
# data.sh: build the local C4 subset at ~/loro/c4local/allenai/c4 (same on both VMs)
set -x
D=~/loro/c4local/allenai/c4; mkdir -p $D/en; cp ~/loro/c4_README.md $D/README.md
REV=1588ec454efa1a09f29cd18ddd04fe05fc8653a2
F=""; for i in $(seq 0 15); do F="$F c4-train.$(printf %05d $i)-of-01024.json.gz"; done
for i in $(seq 0 7); do F="$F c4-validation.$(printf %05d $i)-of-00008.json.gz"; done
for f in $F; do echo $f; done | xargs -P 8 -I{} sh -c "[ -s $D/en/{} ] || curl -sSfL --retry 5 -o $D/en/{} https://huggingface.co/datasets/allenai/c4/resolve/$REV/en/{} || echo DLFAIL {}"
ls -l $D/en | wc -l; du -sh $D; for f in $D/en/*.gz; do gzip -t $f || echo BADGZ $f; done; echo DATA_DONE
