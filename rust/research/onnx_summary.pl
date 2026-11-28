#!/usr/bin/perl
# Summarises the graph of an ONNX file: inputs, outputs, operator counts and
# the size of the stored weights. Reads structure only; runs nothing.
use strict; use warnings;
my ($path) = @ARGV;
open(my $f, '<:raw', $path) or die "$path: $!";
local $/; my $buf = <$f>; close $f;

sub varint { my ($b, $p) = @_; my ($v, $s) = (0, 0);
  while (1) { my $c = ord(substr($$b, $$p++, 1)); $v |= ($c & 0x7f) << $s; last unless $c & 0x80; $s += 7; } return $v; }
# fields of a message: list of [number, wiretype, value]
sub fields { my ($b) = @_; my $p = 0; my @out; my $n = length($$b);
  while ($p < $n) { my $key = varint($b, \$p); my ($num, $wt) = ($key >> 3, $key & 7); my $v;
    if ($wt == 0) { $v = varint($b, \$p); }
    elsif ($wt == 1) { $v = substr($$b, $p, 8); $p += 8; }
    elsif ($wt == 2) { my $l = varint($b, \$p); $v = substr($$b, $p, $l); $p += $l; }
    elsif ($wt == 5) { $v = substr($$b, $p, 4); $p += 4; }
    else { die "wire type $wt at $p"; }
    push @out, [$num, $wt, $v]; }
  return @out; }
sub shape_of { my ($vi) = @_; my ($name, $elem, @dims) = ('', 0);
  for my $x (fields(\$vi)) { $name = $x->[2] if $x->[0] == 1;
    if ($x->[0] == 2) { for my $t (fields(\$x->[2])) { next unless $t->[0] == 1;
      for my $tt (fields(\$t->[2])) { $elem = $tt->[2] if $tt->[0] == 1;
        if ($tt->[0] == 2) { for my $d (fields(\$tt->[2])) { next unless $d->[0] == 1; my $dv = '?';
          for my $dd (fields(\$d->[2])) { $dv = $dd->[2] if $dd->[0] == 1 || $dd->[0] == 2; } push @dims, $dv; } } } } } }
  return "$name: elem $elem [" . join(', ', @dims) . "]"; }

my (%ops, @inputs, @outputs, %init_names); my ($params, $bytes, $nodes) = (0, 0, 0); my %by_type; my @big; my @attrs;
for my $m (fields(\$buf)) {
  print "producer: $m->[2]\n" if $m->[0] == 2;
  print "ir_version: $m->[2]\n" if $m->[0] == 1;
  if ($m->[0] == 8) { my ($dom, $ver) = ('', 0); for my $o (fields(\$m->[2])) { $dom = $o->[2] if $o->[0] == 1; $ver = $o->[2] if $o->[0] == 2; } print "opset: '$dom' $ver\n"; }
  next unless $m->[0] == 7;
  for my $g (fields(\$m->[2])) {
    if ($g->[0] == 1) { $nodes++; my ($op, $name) = ('', ''); my %a;
      for my $n (fields(\$g->[2])) { $op = $n->[2] if $n->[0] == 4; $name = $n->[2] if $n->[0] == 3;
        if ($n->[0] == 5) { my ($an, $ai, @ints) = ('', undef); for my $at (fields(\$n->[2])) { $an = $at->[2] if $at->[0] == 1; $ai = $at->[2] if $at->[0] == 3; push @ints, $at->[2] if $at->[0] == 8 && $at->[1] == 0;
            if ($at->[0] == 8 && $at->[1] == 2) { my $pp = 0; my $s = $at->[2]; while ($pp < length($s)) { push @ints, varint(\$s, \$pp); } } }
          $a{$an} = defined $ai ? $ai : '[' . join(',', @ints) . ']'; } }
      $ops{$op}++;
      push @attrs, "$op " . join(' ', map { "$_=$a{$_}" } sort keys %a) if $op =~ /^(LSTM|GRU|RNN|Conv|ConvTranspose)$/; }
    if ($g->[0] == 5) { my (@dims, $dt, $name, $raw); $dt = 0; $name = ''; $raw = 0;
      for my $t (fields(\$g->[2])) { if ($t->[0] == 1) { if ($t->[1] == 0) { push @dims, $t->[2]; } else { my $pp = 0; my $s = $t->[2]; while ($pp < length($s)) { push @dims, varint(\$s, \$pp); } } }
        $dt = $t->[2] if $t->[0] == 2; $name = $t->[2] if $t->[0] == 8; $raw += length($t->[2]) if $t->[1] == 2 && $t->[0] != 8 && $t->[0] != 1; }
      my $n = 1; $n *= $_ for @dims; $params += $n; $bytes += $raw; $by_type{$dt} += $n; $init_names{$name} = 1;
      push @big, [$n, "$name [" . join(', ', @dims) . "] type $dt"]; }
    push @inputs, shape_of($g->[2]) if $g->[0] == 11;
    push @outputs, shape_of($g->[2]) if $g->[0] == 12; } }
print "nodes: $nodes\n";
print "operators: " . join(', ', map { "$_ x$ops{$_}" } sort { $ops{$b} <=> $ops{$a} } keys %ops) . "\n";
print "inputs:\n"; for (@inputs) { my ($n) = /^([^:]*):/; print "  $_\n" unless $init_names{$n}; }
print "outputs:\n"; print "  $_\n" for @outputs;
print "stored values: $params (" . join(', ', map { "type $_: $by_type{$_}" } sort keys %by_type) . "), $bytes bytes\n";
print "recurrent and convolution layers:\n"; print "  $_\n" for @attrs;
print "largest tensors:\n"; my $i = 0; for (sort { $b->[0] <=> $a->[0] } @big) { print "  $_->[0]  $_->[1]\n"; last if ++$i >= 14; }
