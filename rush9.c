/* Exact 6x6 slide-cost H2 search. Input validated by native9.py. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

typedef uint64_t U;
typedef uint32_t I;
typedef struct {
    U key, full;
    I g, priority, parent, next;
} Node;

typedef struct {
    Node *nodes;
    I *heap, *slots, cap, count, queued;
    I head[18], tail[18], f;
    int bucket;
} State;

/* Slot zero denotes empty. Rebuild in insertion order so newer improvements win. */
static I locate(State *s, U key) {
    I mask = 2*s->cap-1;
    I at = (I)((key*UINT64_C(11400714819323198485)) >> 32) & mask;
    while (s->slots[at] && s->nodes[s->slots[at]].key != key)
        at = (at+1)&mask;
    return at;
}

static int grow(State *s) {
    if (s->cap >= (1u<<27)) return 0;
    I cap = s->cap ? 2*s->cap : 64;
    Node *nodes = realloc(s->nodes, cap*sizeof(Node));
    if (!nodes) return 0;
    s->nodes = nodes;
    if (!s->bucket) {
        I *heap = realloc(s->heap,cap*sizeof(I));
        if (!heap) return 0;
        s->heap = heap;
    }
    free(s->slots);
    s->slots = calloc(2*cap,sizeof(I));
    if (!s->slots) return 0;
    s->cap = cap;
    for (I i=1; i<=s->count; i++)
        s->slots[locate(s,nodes[i].key)] = i;
    return 1;
}

static int earlier(Node *a, I i, I j) {
    return a[i].priority == a[j].priority ? i<j : a[i].priority<a[j].priority;
}

static void push(State *s, I id) {
    Node *a = s->nodes;
    I i = ++s->queued;
    if (s->bucket) {
        I b = a[id].priority % 18;
        if (s->head[b]) a[s->tail[b]].next = id;
        else s->head[b] = id;
        s->tail[b] = id;
    } else {
        while (i>1 && earlier(a,id,s->heap[i/2])) {
            s->heap[i] = s->heap[i/2];
            i /= 2;
        }
        s->heap[i] = id;
    }
}

static I pop(State *s) {
    Node *a = s->nodes;
    if (s->bucket) {
        /* f never decreases, but h may decrease within the current layer. */
        for (;;) {
            I base = (s->f%3)*6;
            for (I b=base; b<base+6; b++) {
                I id = s->head[b];
                if (id) {
                    s->head[b] = a[id].next;
                    s->queued--;
                    return id;
                }
            }
            s->f++;
        }
    }
    I *q=s->heap, top=q[1], last=q[s->queued--], i=1;
    while (2*i <= s->queued) {
        I j = 2*i;
        if (j<s->queued && earlier(a,q[j+1],q[j])) j++;
        if (!earlier(a,q[j],last)) break;
        q[i]=q[j];
        i=j;
    }
    q[i]=last;
    return top;
}

static I h2(U key, U full) {
    I x = key%5;
    if (x==4) return 0;
    I bits = ((I)full >> (14+x)) & (15u >> x);
    return 1 + __builtin_popcount(bits);
}

#ifdef _WIN32
__declspec(dllexport)
#endif
int rush9(int n, const I *spec, U start, int bucket, U *out, I limit, I *stats) {
    if (n<1 || n>18 || !spec || !out || !stats) return -3;
    U masks[18][5], weights[18], size=1, full=0;
    int base[18];
    for (int i=0;i<n;i++) {
        I vertical=spec[3*i], lane=spec[3*i+1], len=spec[3*i+2];
        if (lane>5 || vertical>1 || len<2 || len>3) return -3;
        if (!i && (vertical || lane!=2 || len!=2)) return -3;
        weights[i]=size;
        base[i]=7-len;
        size*=base[i];
        U shape = vertical ? (len==2 ? 65 : 4161) : (len==2 ? 3 : 7);
        for (int p=0;p<base[i];p++)
            masks[i][p]=shape << (vertical ? lane+6*p : lane*6+p);
        U m=masks[i][start/weights[i]%base[i]];
        if (m&full) return -3;
        full |= m;
    }
    if (start>=size) return -3;
    State s={0};
    s.bucket=bucket;
    int answer=-1;
    stats[0]=stats[1]=0;
    if (!grow(&s)) goto done;
    s.f=h2(start,full);
    s.nodes[1]=(Node){start,full,0,s.f*7,0,0};
    s.count=1;
    s.slots[locate(&s,start)]=1;
    push(&s,1);
    while (s.queued) {
        I id=pop(&s);
        Node cur=s.nodes[id];
        if (s.slots[locate(&s,cur.key)]!=id) continue;
        if (cur.key%5==4) {
            if (cur.g>=limit) {answer=-2; goto done;}
            answer=(int)cur.g+1;
            for (I r=answer; r>0; id=s.nodes[id].parent)
                out[--r]=s.nodes[id].key;
            goto done;
        }
        stats[0]++;
        U rem=cur.key;
        for (int i=0;i<n;i++) {
            int p=rem%base[i];
            rem/=base[i];
            U rest=cur.full ^ masks[i][p];
            for (int step=-1;step<=1;step+=2) {
                for (int q=p+step;q>=0 && q<base[i];q+=step) {
                    U m=masks[i][q];
                    if (rest&m) break;
                    U k=cur.key+(q-p)*weights[i];
                    I slot=locate(&s,k), prev=s.slots[slot], g=cur.g+1;
                    if (prev && s.nodes[prev].g<=g) continue;
                    if (s.count+1>=s.cap) {
                        if (!grow(&s)) goto done;
                        slot=locate(&s,k);
                    }
                    I h=h2(k,rest|m), new_id=++s.count;
                    s.nodes[new_id]=(Node){k,rest|m,g,6*(g+h)+h,id,0};
                    s.slots[slot]=new_id;
                    push(&s,new_id);
                }
            }
        }
    }
    answer=0;
done:
    stats[1]=s.count;
    free(s.nodes);
    free(s.heap);
    free(s.slots);
    return answer;
}
